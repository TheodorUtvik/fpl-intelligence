#!/usr/bin/env python3
"""
Rebuild merged data, features, and (optionally) model + prediction snapshot
from local parquet files without calling external APIs.

Handles season-rollover cold starts gracefully (exits 0 when raw FPL parquets
have been archived/not yet fetched) and treats Understat files as optional.

Usage:
    python scripts/rebuild_from_local_data.py [--features-only | --preserve-model]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.refresh_pipeline import engineer_and_train, merge_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS    = ROOT / "models"


def _committed_model_matches(features_path: Path, models_dir: Path) -> bool:
    """
    Return True if `xgboost_model.json` and `feature_cols.json` exist and
    every column expected by the committed model exists in `features.parquet`.
    """
    model_path = models_dir / "xgboost_model.json"
    cols_path = models_dir / "feature_cols.json"
    if not (model_path.exists() and cols_path.exists() and features_path.exists()):
        return False
    try:
        feature_cols = json.loads(cols_path.read_text())
        if not isinstance(feature_cols, list) or not feature_cols:
            return False
        schema_cols = set(pd.read_parquet(features_path).columns)
        return set(feature_cols).issubset(schema_cols)
    except Exception as exc:
        log.warning(f"Could not verify committed model compatibility: {exc}")
        return False


def rebuild(
    features_only: bool = False,
    preserve_model: bool = False,
    raw_dir: Path = RAW,
    processed_dir: Path = PROCESSED,
    models_dir: Path = MODELS,
) -> bool:
    """
    Rebuild local artefacts. Returns True if artefacts were rebuilt, False on
    clean cold-start skip (missing/empty raw FPL files after season rollover).
    """
    log.info("=== Local rebuild (no network) ===")

    core_files = {
        "players":  raw_dir / "fpl_players.parquet",
        "teams":    raw_dir / "fpl_teams.parquet",
        "fixtures": raw_dir / "fpl_fixtures.parquet",
        "gw":       raw_dir / "fpl_gameweeks.parquet",
    }
    missing = [name for name, path in core_files.items() if not path.exists()]
    if missing:
        log.info(
            f"Raw FPL parquets not present ({missing}) — likely post-rollover cold start. "
            "Skipping local rebuild cleanly."
        )
        return False

    players  = pd.read_parquet(core_files["players"])
    teams    = pd.read_parquet(core_files["teams"])
    fixtures = pd.read_parquet(core_files["fixtures"])
    gw_df    = pd.read_parquet(core_files["gw"])

    if players.empty or gw_df.empty:
        log.info(
            "Raw FPL parquets are empty — likely pre-GW1 cold start. "
            "Skipping local rebuild cleanly."
        )
        return False

    us_matches_path = raw_dir / "understat_matches.parquet"
    id_map_path     = processed_dir / "player_id_map.parquet"
    us_matches = pd.read_parquet(us_matches_path) if us_matches_path.exists() else None
    id_map     = pd.read_parquet(id_map_path) if id_map_path.exists() else None

    if us_matches is None or id_map is None:
        log.info("Understat files absent — rebuilding with FPL native stats only.")

    log.info("Merging local FPL + Understat files...")
    merged = merge_data(players, teams, gw_df, id_map=id_map, us_matches=us_matches)
    processed_dir.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(processed_dir / "merged_players.parquet", index=False)
    log.info(f"Merged saved: {processed_dir / 'merged_players.parquet'}")

    if features_only:
        engineer_and_train(
            merged,
            fixtures,
            features_only=True,
            processed_dir=processed_dir,
            models_dir=models_dir,
        )
        log.info("Local features-only rebuild complete.")
        return True

    if preserve_model:
        engineer_and_train(
            merged,
            fixtures,
            features_only=True,
            processed_dir=processed_dir,
            models_dir=models_dir,
        )
        if _committed_model_matches(processed_dir / "features.parquet", models_dir):
            log.info("Committed model matches features.parquet — preserving models/ without retraining.")
            return True
        log.info("Committed model missing or schema changed — retraining model...")

    log.info("Rebuilding features/model/predictions from merged data...")
    engineer_and_train(
        merged,
        fixtures,
        features_only=False,
        processed_dir=processed_dir,
        models_dir=models_dir,
    )
    log.info("Local rebuild complete.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--features-only",
        action="store_true",
        help="Rebuild merged_players.parquet and features.parquet only; never train or touch models/.",
    )
    group.add_argument(
        "--preserve-model",
        action="store_true",
        help="Rebuild features and skip retraining if committed models/ already matches feature_cols.json.",
    )
    args = parser.parse_args()
    rebuild(features_only=args.features_only, preserve_model=args.preserve_model)


if __name__ == "__main__":
    main()
