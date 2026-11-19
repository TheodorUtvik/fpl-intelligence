"""
app/data_loader.py

Centralised, mtime-aware cached data loading for all Dash pages.
Disk updates from pipeline runs invalidate caches automatically without a
process restart, and DataFrame accessors return defensive copies.
"""

from __future__ import annotations

import sys
from collections.abc import Hashable
from functools import lru_cache
from pathlib import Path

import pandas as pd

# Allow imports from project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.optimize import FPLOptimizer  # noqa: E402
from src.models.predict import FPLPredictor  # noqa: E402
from src.utils import completeness_threshold  # noqa: E402

PROCESSED   = ROOT / "data" / "processed"
PREDICTIONS = ROOT / "data" / "predictions"
RAW         = ROOT / "data" / "raw"
MODELS      = ROOT / "models"

POSITION_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POS_ORDER    = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}

# Columns returned by get_players_with_predictions() — kept as a constant
# so the cold-start empty-DataFrame fallback has the same shape callers expect.
POOL_COLUMNS = [
    "player_id", "now_cost", "predicted_pts", "games_played",
    "rolling_pts_3gw", "rolling_xg_3gw", "rolling_xa_3gw",
    "ownership_pct", "fdr_next", "web_name", "position", "team",
    "status", "team_name", "pts_per_million", "pos_order",
    "prediction_available",
]


# ── Cache signature helpers ──────────────────────────────────────────────────

def _path_sig(path: Path) -> tuple[str, int, int]:
    try:
        st = path.stat()
        return (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return (str(path), 0, 0)


def _dir_sig(directory: Path, pattern: str = "*") -> tuple:
    if not directory.exists():
        return (str(directory), ())
    entries = []
    for p in sorted(directory.glob(pattern)):
        try:
            st = p.stat()
            entries.append((p.name, st.st_mtime_ns, st.st_size))
        except OSError:
            continue
    return (str(directory), tuple(entries))


def _data_signature() -> tuple:
    """Combined mtime/size signature across all core runtime artifacts."""
    return (
        _path_sig(PROCESSED / "features.parquet"),
        _path_sig(RAW / "fpl_players.parquet"),
        _path_sig(RAW / "fpl_fixtures.parquet"),
        _path_sig(RAW / "fpl_teams.parquet"),
        _path_sig(RAW / "fpl_gameweeks.parquet"),
        _dir_sig(MODELS),
        _dir_sig(PREDICTIONS, "gw*.parquet"),
    )


# ── Core raw/processed loaders ───────────────────────────────────────────────

@lru_cache(maxsize=4)
def _load_features_cached(_sig: tuple[str, int, int]) -> pd.DataFrame:
    path = PROCESSED / "features.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_features() -> pd.DataFrame:
    """Return features.parquet or an empty DataFrame if not built yet."""
    return _load_features_cached(_path_sig(PROCESSED / "features.parquet")).copy()


load_features.cache_clear = _load_features_cached.cache_clear
load_features.cache_info = _load_features_cached.cache_info


@lru_cache(maxsize=4)
def _load_fpl_players_cached(_sig: tuple[str, int, int]) -> pd.DataFrame:
    path = RAW / "fpl_players.parquet"
    if not path.exists():
        return pd.DataFrame(columns=[
            "id", "web_name", "position", "team", "status", "now_cost", "element_type",
        ])
    df = pd.read_parquet(path)
    if "element_type" in df.columns:
        df["position"] = df["element_type"].map(POSITION_MAP)
    return df


def load_fpl_players() -> pd.DataFrame:
    return _load_fpl_players_cached(_path_sig(RAW / "fpl_players.parquet")).copy()


load_fpl_players.cache_clear = _load_fpl_players_cached.cache_clear
load_fpl_players.cache_info = _load_fpl_players_cached.cache_info


@lru_cache(maxsize=4)
def _load_fixtures_cached(_sig: tuple[str, int, int]) -> pd.DataFrame:
    path = RAW / "fpl_fixtures.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def load_fixtures() -> pd.DataFrame:
    return _load_fixtures_cached(_path_sig(RAW / "fpl_fixtures.parquet")).copy()


load_fixtures.cache_clear = _load_fixtures_cached.cache_clear
load_fixtures.cache_info = _load_fixtures_cached.cache_info

load_fpl_fixtures = load_fixtures


@lru_cache(maxsize=4)
def _load_teams_cached(_sig: tuple[str, int, int]) -> pd.DataFrame:
    path = RAW / "fpl_teams.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["id", "name", "short_name"])
    return pd.read_parquet(path)


def load_teams() -> pd.DataFrame:
    return _load_teams_cached(_path_sig(RAW / "fpl_teams.parquet")).copy()


load_teams.cache_clear = _load_teams_cached.cache_clear
load_teams.cache_info = _load_teams_cached.cache_info

load_fpl_teams = load_teams


@lru_cache(maxsize=4)
def _load_fpl_gameweeks_cached(_sig: tuple[str, int, int]) -> pd.DataFrame:
    path = RAW / "fpl_gameweeks.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["player_id", "round", "total_points", "minutes"])
    return pd.read_parquet(path)


def load_fpl_gameweeks() -> pd.DataFrame:
    return _load_fpl_gameweeks_cached(_path_sig(RAW / "fpl_gameweeks.parquet")).copy()


load_fpl_gameweeks.cache_clear = _load_fpl_gameweeks_cached.cache_clear
load_fpl_gameweeks.cache_info = _load_fpl_gameweeks_cached.cache_info


# ── Model & optimizer accessors ──────────────────────────────────────────────

@lru_cache(maxsize=2)
def _get_predictor_cached(_sig: tuple) -> FPLPredictor | None:
    p = FPLPredictor(models_dir=MODELS)
    try:
        p.load()
    except FileNotFoundError:
        return None
    return p


def get_predictor() -> FPLPredictor | None:
    """
    Return the trained predictor, or None if no model has been trained yet
    for the current season.
    """
    return _get_predictor_cached(_dir_sig(MODELS))


get_predictor.cache_clear = _get_predictor_cached.cache_clear
get_predictor.cache_info = _get_predictor_cached.cache_info


@lru_cache(maxsize=1)
def get_optimizer() -> FPLOptimizer:
    return FPLOptimizer(budget=100.0)


# ── Gameweek & season metadata ───────────────────────────────────────────────

@lru_cache(maxsize=4)
def _get_latest_gw_cached(_sig: tuple[str, int, int], _thresh_id: int) -> int:
    features = load_features()
    if features.empty or "round" not in features.columns:
        return 0
    counts = features.groupby("round").size()
    threshold = completeness_threshold(counts)
    complete = counts[counts >= threshold].index
    if complete.empty:
        return 0
    return int(complete.max())


def get_latest_gw() -> int:
    """
    Return the latest gameweek that has enough data to be considered complete,
    or 0 if no complete gameweek exists yet.
    """
    return _get_latest_gw_cached(
        _path_sig(PROCESSED / "features.parquet"),
        id(completeness_threshold),
    )


get_latest_gw.cache_clear = _get_latest_gw_cached.cache_clear
get_latest_gw.cache_info = _get_latest_gw_cached.cache_info


@lru_cache(maxsize=4)
def _get_current_season_cached(_sig: tuple[str, int, int]) -> str | None:
    fixtures = load_fixtures()
    if not {"event", "kickoff_time"}.issubset(fixtures.columns):
        return None
    kickoffs = pd.to_datetime(
        fixtures.loc[fixtures["event"] == 1, "kickoff_time"], utc=True, errors="coerce"
    ).dropna()
    if kickoffs.empty:
        return None
    year = int(kickoffs.min().year)
    return f"{year}-{str(year + 1)[-2:]}"


def get_current_season() -> str | None:
    """Identify the data season from GW1 fixtures, never the computer's date."""
    return _get_current_season_cached(_path_sig(RAW / "fpl_fixtures.parquet"))


get_current_season.cache_clear = _get_current_season_cached.cache_clear
get_current_season.cache_info = _get_current_season_cached.cache_info


def get_predict_gw() -> int:
    """The next GW covered by current predictions (capped at 38); 0 when unavailable."""
    latest = get_latest_gw()
    return min(latest + 1, 38) if latest > 0 else 0


def get_current_prediction_gw() -> int:
    """Alias for get_predict_gw() kept for backward compatibility."""
    return get_predict_gw()


def predictions_available() -> bool:
    """True once there is at least one complete current-season GW and a trained model."""
    return get_latest_gw() > 0 and get_predictor() is not None


# ── Player prediction pool ───────────────────────────────────────────────────

def _build_players_pool(latest_gw: int, predictor: FPLPredictor | None) -> pd.DataFrame:
    features = load_features()
    fpl      = load_fpl_players()
    if fpl.empty:
        return pd.DataFrame(columns=POOL_COLUMNS)

    latest_df = (
        features[features["round"] == latest_gw].copy()
        if latest_gw > 0 and predictor is not None and not features.empty and "round" in features.columns
        else pd.DataFrame(columns=["player_id"])
    )
    latest_df["predicted_pts"] = predictor.predict(latest_df) if not latest_df.empty else []

    if "games_played" in latest_df.columns:
        latest_df = (
            latest_df
            .sort_values(["player_id", "games_played", "predicted_pts"])
            .drop_duplicates(subset=["player_id"], keep="last")
        )
    else:
        latest_df = (
            latest_df
            .sort_values(["player_id", "predicted_pts"])
            .drop_duplicates(subset=["player_id"], keep="last")
        )

    fpl_meta = fpl[["id", "web_name", "position", "team", "status", "now_cost"]].rename(
        columns={"id": "player_id"}
    )

    forecast_cols = [
        "player_id", "predicted_pts", "games_played",
        "rolling_pts_3gw", "rolling_xg_3gw", "rolling_xa_3gw",
        "ownership_pct", "fdr_next",
    ]
    pool = fpl_meta.merge(latest_df.reindex(columns=forecast_cols), on="player_id", how="left")
    pool["prediction_available"] = pool["predicted_pts"].notna()
    pool["predicted_pts"] = pool["predicted_pts"].fillna(0.0)
    for col in forecast_cols[2:]:
        pool[col] = pool[col].fillna(0.0 if col != "fdr_next" else 3.0)
    pool = pool.dropna(subset=["now_cost", "position", "predicted_pts"])
    pool = pool[pool["now_cost"] > 0]

    teams = load_teams()[["id", "short_name"]].rename(
        columns={"id": "team", "short_name": "team_name"}
    )
    pool = pool.merge(teams, on="team", how="left")

    pool["pts_per_million"] = pool["predicted_pts"] / pool["now_cost"]
    pool["pos_order"] = pool["position"].map(POS_ORDER)

    return pool.reindex(columns=POOL_COLUMNS).reset_index(drop=True)


@lru_cache(maxsize=4)
def _get_players_with_predictions_cached(
    _players_sig: tuple[str, int, int],
    _teams_sig: tuple[str, int, int],
    _features_sig: tuple[str, int, int],
    latest_gw: int,
    predictor: FPLPredictor | None,
) -> pd.DataFrame:
    return _build_players_pool(latest_gw, predictor)


def get_players_with_predictions() -> pd.DataFrame:
    """
    Current ownership/price metadata with predictions for the latest complete
    GW. A player without a forecast stays in the pool with zero points and
    prediction_available=False, so saved squads never silently lose players.
    """
    latest_gw = get_latest_gw()
    predictor = get_predictor()
    if isinstance(predictor, Hashable):
        return _get_players_with_predictions_cached(
            _path_sig(RAW / "fpl_players.parquet"),
            _path_sig(RAW / "fpl_teams.parquet"),
            _path_sig(PROCESSED / "features.parquet"),
            latest_gw,
            predictor,
        ).copy()
    return _build_players_pool(latest_gw, predictor).copy()


get_players_with_predictions.cache_clear = _get_players_with_predictions_cached.cache_clear
get_players_with_predictions.cache_info = _get_players_with_predictions_cached.cache_info


@lru_cache(maxsize=4)
def _get_available_players_cached(
    _players_sig: tuple[str, int, int],
    _teams_sig: tuple[str, int, int],
    _features_sig: tuple[str, int, int],
    latest_gw: int,
    predictor: FPLPredictor | None,
) -> pd.DataFrame:
    pool = _get_players_with_predictions_cached(
        _players_sig, _teams_sig, _features_sig, latest_gw, predictor
    )
    if pool.empty:
        return pool
    return pool[(pool["status"] == "a") & pool["prediction_available"]].reset_index(drop=True)


def get_available_players() -> pd.DataFrame:
    latest_gw = get_latest_gw()
    predictor = get_predictor()
    if isinstance(predictor, Hashable):
        return _get_available_players_cached(
            _path_sig(RAW / "fpl_players.parquet"),
            _path_sig(RAW / "fpl_teams.parquet"),
            _path_sig(PROCESSED / "features.parquet"),
            latest_gw,
            predictor,
        ).copy()
    pool = get_players_with_predictions()
    if pool.empty:
        return pool
    return pool[(pool["status"] == "a") & pool["prediction_available"]].copy()


get_available_players.cache_clear = _get_available_players_cached.cache_clear
get_available_players.cache_info = _get_available_players_cached.cache_info


# ── Prediction snapshots ─────────────────────────────────────────────────────

def get_prediction_history_gws() -> list[int]:
    """
    Return a sorted list of GW numbers for which a prediction snapshot exists
    in data/predictions/.
    """
    if not PREDICTIONS.exists():
        return []
    gws = []
    for f in PREDICTIONS.glob("gw*.parquet"):
        try:
            gws.append(int(f.stem.replace("gw", "")))
        except ValueError:
            pass
    return sorted(gws)


def load_predictions_for_gw(predict_gw: int) -> pd.DataFrame:
    """
    Load a saved prediction snapshot for a specific GW.
    Safely attaches team_name, status, and pts_per_million without creating
    duplicate merge columns (_x/_y).
    """
    path = PREDICTIONS / f"gw{predict_gw}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No prediction snapshot for GW{predict_gw}")

    df = pd.read_parquet(path)
    if "games_played" in df.columns:
        df = (
            df
            .sort_values(["player_id", "games_played", "predicted_pts"])
            .drop_duplicates(subset=["player_id"], keep="last")
            .reset_index(drop=True)
        )
    else:
        df = (
            df
            .sort_values(["player_id", "predicted_pts"])
            .drop_duplicates(subset=["player_id"], keep="last")
            .reset_index(drop=True)
        )

    if "team_name" not in df.columns and "team" in df.columns:
        teams = load_teams()[["id", "short_name"]].rename(
            columns={"id": "team", "short_name": "team_name"}
        )
        df = df.merge(teams, on="team", how="left")

    fpl = load_fpl_players()
    if not fpl.empty and "id" in fpl.columns:
        attach_cols = [
            c for c in ("web_name", "status", "position")
            if c not in df.columns and c in fpl.columns
        ]
        if attach_cols:
            fpl_meta = fpl[["id", *attach_cols]].rename(columns={"id": "player_id"})
            df = df.merge(fpl_meta, on="player_id", how="left")

    if "status" not in df.columns:
        df["status"] = "a"
    else:
        df["status"] = df["status"].fillna("a")

    if "value" in df.columns and "now_cost" not in df.columns:
        df = df.rename(columns={"value": "now_cost"})

    if "now_cost" in df.columns and "predicted_pts" in df.columns:
        df["pts_per_million"] = df["predicted_pts"] / df["now_cost"].replace(0, float("nan"))
    if "position" in df.columns:
        df["pos_order"] = df["position"].map(POS_ORDER)
    return df.reset_index(drop=True)


def get_features_for_player(player_id: int) -> pd.DataFrame:
    """Return all feature rows for a single player, sorted by round."""
    features = load_features()
    if features.empty or "player_id" not in features.columns:
        return pd.DataFrame()
    return features[features["player_id"] == player_id].sort_values("round").reset_index(drop=True)


# ── Season-long calibration (predicted vs actual, all saved snapshots) ───────

def _season_dirs() -> dict[str, dict[str, Path]]:
    """
    Map a season key to its {predictions, raw} directories: "current" for
    the live season, plus one entry per archived season (most recent first).
    """
    dirs: dict[str, dict[str, Path]] = {"current": {"predictions": PREDICTIONS, "raw": RAW}}
    archive_root = ROOT / "data" / "archive"
    if archive_root.exists():
        for d in sorted((p for p in archive_root.iterdir() if p.is_dir()), reverse=True):
            dirs[d.name] = {"predictions": d / "predictions", "raw": d / "raw"}
    return dirs


@lru_cache(maxsize=16)
def _get_season_calibration_cached(
    season_key: str,
    pred_dir_str: str,
    gw_path_str: str,
    teams_path_str: str,
    _pred_sig: tuple,
    _gw_sig: tuple[str, int, int],
    _teams_sig: tuple[str, int, int],
) -> pd.DataFrame:
    pred_dir   = Path(pred_dir_str)
    gw_path    = Path(gw_path_str)
    teams_path = Path(teams_path_str)

    if not pred_dir.exists() or not gw_path.exists():
        return pd.DataFrame()

    actuals = pd.read_parquet(gw_path)
    if not {"player_id", "round", "total_points", "minutes"}.issubset(actuals.columns):
        return pd.DataFrame()

    # Aggregate double-gameweek fixtures per (round, player_id) BEFORE filtering
    # or merging so DGW players get one row with their true summed GW points.
    agg_actuals = (
        actuals[["player_id", "round", "total_points", "minutes"]]
        .groupby(["round", "player_id"], as_index=False)
        .agg(total_points=("total_points", "sum"), minutes=("minutes", "sum"))
    )

    teams_df = None
    if teams_path.exists():
        t = pd.read_parquet(teams_path)
        if {"id", "short_name"}.issubset(t.columns):
            teams_df = t[["id", "short_name"]].rename(
                columns={"id": "team", "short_name": "team_name"}
            )

    rows = []
    for f in sorted(pred_dir.glob("gw*.parquet")):
        try:
            predict_gw = int(f.stem.replace("gw", ""))
        except ValueError:
            continue
        snap = pd.read_parquet(f)
        if not {"player_id", "predicted_pts"}.issubset(snap.columns):
            continue
        cols = ["player_id", "predicted_pts"]
        for c in ("web_name", "position", "team", "team_name", "rolling_pts_3gw"):
            if c in snap.columns:
                cols.append(c)
        snap = snap[cols].drop_duplicates(subset=["player_id"], keep="last").copy()
        snap["predict_gw"] = predict_gw

        if "team_name" not in snap.columns and "team" in snap.columns and teams_df is not None:
            snap = snap.merge(teams_df, on="team", how="left")

        act = agg_actuals[(agg_actuals["round"] == predict_gw) & (agg_actuals["minutes"] > 0)]
        merged = snap.merge(act[["player_id", "total_points"]], on="player_id", how="inner")
        if merged.empty:
            continue
        merged = merged.rename(columns={"total_points": "actual_pts"})
        merged["diff"] = merged["actual_pts"] - merged["predicted_pts"]
        rows.append(merged)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def get_season_calibration(season_key: str) -> pd.DataFrame:
    """
    One row per (predict_gw, player_id) who featured that GW, across every
    saved prediction snapshot for `season_key` ("current" or an archive label
    such as "2025-26"). Double-gameweek rows are summed per (round, player_id).
    """
    dirs = _season_dirs()
    if season_key not in dirs:
        return pd.DataFrame()

    pred_dir   = dirs[season_key]["predictions"]
    gw_path    = dirs[season_key]["raw"] / "fpl_gameweeks.parquet"
    teams_path = dirs[season_key]["raw"] / "fpl_teams.parquet"
    return _get_season_calibration_cached(
        season_key,
        str(pred_dir),
        str(gw_path),
        str(teams_path),
        _dir_sig(pred_dir, "gw*.parquet"),
        _path_sig(gw_path),
        _path_sig(teams_path),
    ).copy()


get_season_calibration.cache_clear = _get_season_calibration_cached.cache_clear
get_season_calibration.cache_info = _get_season_calibration_cached.cache_info


def get_calibration_season_options() -> list[dict[str, str]]:
    """
    Season keys with at least one usable prediction snapshot, most recent
    first, as [{"label": ..., "value": ...}] ready for a dbc.Select.
    """
    options = []
    for key in _season_dirs():
        if not get_season_calibration(key).empty:
            label = "Current season" if key == "current" else f"{key} (archived)"
            options.append({"label": label, "value": key})
    return options


# ── Positional MAE & fixture horizon helpers ─────────────────────────────────

@lru_cache(maxsize=16)
def _get_positional_mae_cached(
    season: str,
    _pred_sig: tuple,
    _gw_sig: tuple[str, int, int],
) -> tuple[tuple[str, float], ...]:
    cal = get_season_calibration(season)
    if cal.empty or "position" not in cal.columns or "diff" not in cal.columns:
        return ()
    grouped = cal.groupby("position")["diff"].apply(lambda s: round(float(s.abs().mean()), 2))
    return tuple(
        (pos, float(grouped[pos]))
        for pos in ("GKP", "DEF", "MID", "FWD")
        if pos in grouped.index and pd.notna(grouped[pos])
    )


def get_positional_mae(season: str = "current") -> dict[str, float]:
    """
    Return historical out-of-sample MAE per position (GKP/DEF/MID/FWD) for
    the requested season, falling back cleanly to {}.
    """
    dirs = _season_dirs()
    if season not in dirs:
        return {}
    pred_dir = dirs[season]["predictions"]
    gw_path  = dirs[season]["raw"] / "fpl_gameweeks.parquet"
    items = _get_positional_mae_cached(
        season,
        _dir_sig(pred_dir, "gw*.parquet"),
        _path_sig(gw_path),
    )
    return dict(items)


get_positional_mae.cache_clear = _get_positional_mae_cached.cache_clear
get_positional_mae.cache_info = _get_positional_mae_cached.cache_info


def _fallback_team_horizon(
    fixtures_df: pd.DataFrame,
    teams_df: pd.DataFrame,
    start_gw: int,
    n_gws: int = 3,
) -> dict[int, list[dict]]:
    if fixtures_df.empty or teams_df.empty or start_gw <= 0:
        return {}
    needed = {"event", "team_h", "team_a", "team_h_difficulty", "team_a_difficulty"}
    if not needed.issubset(fixtures_df.columns):
        return {}
    short_map = dict(zip(teams_df["id"], teams_df["short_name"]))
    gws = list(range(start_gw, min(start_gw + n_gws, 39)))
    sub = fixtures_df[fixtures_df["event"].isin(gws)]
    horizon: dict[int, list[dict]] = {}
    for team_id in teams_df["id"].tolist():
        tid = int(team_id)
        entries: list[dict] = []
        for gw in gws:
            gw_fix = sub[(sub["event"] == gw) & ((sub["team_h"] == tid) | (sub["team_a"] == tid))]
            matches = []
            for _, fx in gw_fix.iterrows():
                is_home = int(fx["team_h"]) == tid
                opp_id = int(fx["team_a"] if is_home else fx["team_h"])
                fdr = int(fx["team_h_difficulty"] if is_home else fx["team_a_difficulty"])
                matches.append({
                    "opp": short_map.get(opp_id, str(opp_id)),
                    "is_home": is_home,
                    "fdr": fdr,
                })
            entries.append({"gw": gw, "matches": matches})
        horizon[tid] = entries
    return horizon


def get_team_horizon(n_gws: int = 3, start_gw: int | None = None) -> dict[int, list[dict]]:
    """
    Return the next `n_gws` fixtures per team ID starting at `start_gw`
    (defaults to get_predict_gw()).
    """
    gw = start_gw if start_gw is not None else get_predict_gw()
    fixtures = load_fpl_fixtures()
    teams    = load_fpl_teams()
    if gw <= 0 or fixtures.empty or teams.empty:
        return {}
    try:
        from app.components.fixture_horizon import compute_team_horizon  # noqa: PLC0415
        return compute_team_horizon(fixtures, teams, start_gw=gw, n_gws=n_gws)
    except ImportError:
        return _fallback_team_horizon(fixtures, teams, start_gw=gw, n_gws=n_gws)


def clear_caches() -> None:
    """Clear every lru_cache managed by app.data_loader."""
    for fn in (
        _load_features_cached,
        _load_fpl_players_cached,
        _load_fixtures_cached,
        _load_teams_cached,
        _load_fpl_gameweeks_cached,
        _get_predictor_cached,
        get_optimizer,
        _get_latest_gw_cached,
        _get_current_season_cached,
        _get_players_with_predictions_cached,
        _get_available_players_cached,
        _get_season_calibration_cached,
        _get_positional_mae_cached,
    ):
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()
