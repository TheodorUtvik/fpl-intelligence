"""
FPL points predictor.

Wraps the trained XGBoost model and a lazily constructed SHAP TreeExplainer
for use by the Dash app and the LP optimizer.

Usage
-----
    from src.models.predict import FPLPredictor

    predictor = FPLPredictor()
    predictor.load()                            # loads model + feature list from models/
    preds = predictor.predict(features_df)      # pd.Series of predicted pts (>= 0.0)
    shap_vals = predictor.explain(features_df)  # shap.Explanation object (lazy explainer)
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.engineer import META_COLS, MODEL_FEATURE_COLS, TARGET_COL

# shap and xgboost are imported lazily inside methods — both are heavy
# at import time (shap triggers numba/CUDA probing; xgb is large).
# This keeps app startup fast; the cost is paid once on first use.

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent.parent / "models"

_EXCLUDED_COLS = set(META_COLS) | {TARGET_COL}


class FPLPredictor:
    """
    Train, save, load and serve the XGBoost prediction model.

    Parameters
    ----------
    models_dir : Path, optional
        Directory where model artefacts are stored.
        Defaults to the project-level `models/` folder.
    """

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.model = None          # xgb.XGBRegressor — loaded lazily
        self.explainer = None      # shap.TreeExplainer — constructed lazily on explain()
        self.feature_cols: list[str] | None = None

    # ------------------------------------------------------------------
    # Hyperparameter schedule
    # ------------------------------------------------------------------

    @staticmethod
    def _adaptive_params(n_rows: int) -> dict:
        """
        Return sample-size-adaptive XGBoost hyperparameters so early-season
        training sets (< 4,000 rows) stay strongly regularised and scale
        smoothly in capacity as more gameweeks accumulate.
        """
        if n_rows < 2000:
            return {
                "n_estimators": 150,
                "max_depth": 3,
                "learning_rate": 0.05,
                "min_child_weight": 15,
                "subsample": 0.8,
                "colsample_bytree": 0.75,
                "reg_alpha": 0.5,
                "reg_lambda": 5.0,
            }
        if n_rows < 4000:
            return {
                "n_estimators": 220,
                "max_depth": 3,
                "learning_rate": 0.05,
                "min_child_weight": 10,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.3,
                "reg_lambda": 3.0,
            }
        if n_rows < 10000:
            return {
                "n_estimators": 300,
                "max_depth": 4,
                "learning_rate": 0.045,
                "min_child_weight": 6,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.2,
                "reg_lambda": 2.0,
            }
        return {
            "n_estimators": 400,
            "max_depth": 5,
            "learning_rate": 0.04,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_feature_cols(features_df: pd.DataFrame) -> list[str]:
        """
        Derive training feature columns directly from the canonical
        `MODEL_FEATURE_COLS` schema (never trusting a potentially stale
        `models/feature_cols.json`).
        """
        cols = [c for c in MODEL_FEATURE_COLS if c in features_df.columns]
        if cols:
            return cols
        return [
            c for c in features_df.columns
            if c not in _EXCLUDED_COLS and pd.api.types.is_numeric_dtype(features_df[c])
        ]

    def train(
        self,
        features_df: pd.DataFrame,
        params: dict | None = None,
    ) -> "FPLPredictor":
        """
        Fit XGBoost on the training features DataFrame.

        Parameters
        ----------
        features_df : pd.DataFrame
            Output of FeatureEngineer.fit_transform() — must contain
            model feature columns and `pts_next_gw`.
        params : dict, optional
            Explicit XGBoost hyperparameters. Merged on top of the
            sample-size-adaptive defaults (or best_params.json if present).

        Returns
        -------
        self
        """
        import xgboost as xgb  # noqa: PLC0415

        if TARGET_COL not in features_df.columns:
            raise ValueError(f"Training DataFrame missing target column {TARGET_COL!r}.")

        clean_df = features_df.dropna(subset=[TARGET_COL])
        dropped = len(features_df) - len(clean_df)
        if dropped > 0:
            logger.warning(f"Dropped {dropped} training rows with null {TARGET_COL}.")
        if clean_df.empty:
            raise ValueError("Cannot train FPLPredictor: zero rows with non-null target.")

        self.feature_cols = self._resolve_feature_cols(clean_df)
        if not self.feature_cols:
            raise ValueError("Cannot train FPLPredictor: no usable feature columns found.")

        X = self._prepare_X(clean_df)
        y = pd.to_numeric(clean_df[TARGET_COL], errors="coerce")

        adaptive = self._adaptive_params(len(X))
        overrides = params if params is not None else self._load_best_params()
        cfg = {**adaptive, **overrides}

        logger.info(
            f"Training XGBoost on {len(X)} rows, {len(self.feature_cols)} features "
            f"(max_depth={cfg['max_depth']}, n_estimators={cfg['n_estimators']}, "
            f"min_child_weight={cfg['min_child_weight']}, reg_lambda={cfg['reg_lambda']})..."
        )

        self.model = xgb.XGBRegressor(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            min_child_weight=cfg["min_child_weight"],
            subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"],
            reg_alpha=cfg["reg_alpha"],
            reg_lambda=cfg["reg_lambda"],
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        self.model.fit(X, y)
        # Constructed lazily on first explain() call — never pickled to disk
        self.explainer = None
        logger.info("Training complete.")
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _prepare_X(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Select self.feature_cols in exact order, filling any missing optional cols with 0.0."""
        missing = [c for c in self.feature_cols if c not in features_df.columns]
        if missing:
            logger.debug(f"Filling missing optional feature columns with 0.0: {missing}")
        X = features_df.reindex(columns=self.feature_cols, fill_value=0.0).copy()
        for col in self.feature_cols:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)
        return X

    def predict(self, features_df: pd.DataFrame) -> pd.Series:
        """
        Return predicted next-GW points for each row, clipped to >= 0.0.
        """
        self._check_loaded()
        X = self._prepare_X(features_df)
        preds = np.clip(self.model.predict(X), 0.0, None)
        return pd.Series(preds, index=features_df.index, name="predicted_pts")

    def explain(self, features_df: pd.DataFrame):
        """
        Return SHAP values for the given rows, lazily constructing
        `shap.TreeExplainer(self.model)` on first call.
        """
        self._check_loaded()
        if self.explainer is None:
            import shap  # noqa: PLC0415
            self.explainer = shap.TreeExplainer(self.model)
        X = self._prepare_X(features_df)
        return self.explainer(X)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Save model JSON and feature list to models_dir (no binary pickle)."""
        self._check_loaded()
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.model.save_model(self.models_dir / "xgboost_model.json")

        with open(self.models_dir / "feature_cols.json", "w") as f:
            json.dump(self.feature_cols, f)

        logger.info(f"Model saved to {self.models_dir}")

    def load(self) -> "FPLPredictor":
        """Load model JSON and feature list from models_dir (SHAP explainer stays lazy)."""
        model_path = self.models_dir / "xgboost_model.json"
        cols_path = self.models_dir / "feature_cols.json"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run the pipeline to train a model first."
            )
        if not cols_path.exists():
            raise FileNotFoundError(
                f"Feature column schema not found at {cols_path}."
            )

        import xgboost as xgb  # noqa: PLC0415
        self.model = xgb.XGBRegressor()
        self.model.load_model(model_path)

        with open(cols_path) as f:
            self.feature_cols = json.load(f)

        self.explainer = None
        logger.info("Model loaded.")
        return self

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_loaded(self) -> None:
        if self.model is None or self.feature_cols is None:
            raise RuntimeError("Model not loaded. Call .load() or .train() first.")

    def _load_best_params(self) -> dict:
        params_path = self.models_dir / "best_params.json"
        if params_path.exists():
            with open(params_path) as f:
                logger.info("Loaded hyperparameters from best_params.json")
                return json.load(f)
        return {}
