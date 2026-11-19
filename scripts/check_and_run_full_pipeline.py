#!/usr/bin/env python3
"""
Stage 2 — Full pipeline & optional Understat enrichment.

Runs cleanly with zero hard dependency on Understat:
  1. If Stage 1 fetched a GW that hasn't been trained yet (`fpl_gw > full_gw`),
     runs IMMEDIATELY (no 48-96h block!): attempts Understat refresh via the
     GET client, updates `player_id_map.parquet` headlessly if available, or
     falls back cleanly to cached Understat + FPL native Opta stats, retrains,
     and publishes predictions.
  2. If Stage 1 already published Opta-first predictions (`fpl_gw == full_gw`)
     but Understat enrichment hasn't caught up yet (`fpl_gw > understat_gw`),
     attempts a non-fatal Understat refresh: if Understat is ready for `fpl_gw`,
     re-merges, retrains, and refreshes predictions; otherwise exits 0 cleanly
     (and stops polling after 96h).

Usage:
    python scripts/check_and_run_full_pipeline.py
"""

import json
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

RAW        = ROOT / "data" / "raw"
PROCESSED  = ROOT / "data" / "processed"
STATE_FILE = ROOT / "data" / "pipeline_state.json"

UNDERSTAT_POLL_MAX_HOURS = 96  # stop polling enrichment if Understat never updates for a GW


def set_gha_output(key: str, value: str) -> None:
    """Write a step output for GitHub Actions (no-op outside CI)."""
    gha_output = os.getenv("GITHUB_OUTPUT")
    if gha_output:
        with open(gha_output, "a") as fh:
            fh.write(f"{key}={value}\n")


def load_state() -> dict:
    if STATE_FILE.exists():
        state = json.loads(STATE_FILE.read_text())
        state.setdefault("season", None)
        state.setdefault("understat_gw", state.get("full_pipeline_gw", 0))
        return state
    return {
        "season": None,
        "fpl_fetched_gw": 0,
        "fpl_fetched_at": None,
        "full_pipeline_gw": 0,
        "understat_gw": 0,
    }


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))


def main() -> None:
    log.info("=== Stage 2: Full pipeline & Understat enrichment check ===")

    state = load_state()
    fpl_gw       = int(state.get("fpl_fetched_gw", 0) or 0)
    full_gw      = int(state.get("full_pipeline_gw", 0) or 0)
    understat_gw = int(state.get("understat_gw", full_gw) or 0)
    fetched_at_str = state.get("fpl_fetched_at")

    log.info(
        f"State: fpl_fetched_gw={fpl_gw}, full_pipeline_gw={full_gw}, "
        f"understat_gw={understat_gw}, fpl_fetched_at={fetched_at_str}"
    )

    needs_predictions = fpl_gw > full_gw
    needs_enrichment  = fpl_gw > understat_gw

    if not needs_predictions and not needs_enrichment:
        log.info("Both predictions and Understat enrichment are up to date. Nothing to do.")
        set_gha_output("ran", "false")
        sys.exit(0)

    season = state.get("season")
    if not season:
        log.error("pipeline_state.json has no 'season' field. Run Stage 1 first.")
        set_gha_output("ran", "false")
        sys.exit(1)

    # If predictions are already published and only optional Understat enrichment
    # is pending, stop polling after 96 hours so we don't retry indefinitely.
    if not needs_predictions and needs_enrichment and fetched_at_str:
        fetched_at = datetime.fromisoformat(fetched_at_str)
        elapsed = datetime.now(timezone.utc) - fetched_at
        if elapsed >= timedelta(hours=UNDERSTAT_POLL_MAX_HOURS):
            log.info(
                f"Over {UNDERSTAT_POLL_MAX_HOURS}h elapsed since GW{fpl_gw} FPL fetch and "
                "Opta-first predictions are already live. Marking Understat enrichment complete."
            )
            state["understat_gw"] = fpl_gw
            save_state(state)
            set_gha_output("ran", "true")
            sys.exit(0)

    # Import heavy modules inline to keep skip paths fast
    import pandas as pd

    from scripts.refresh_pipeline import engineer_and_train, merge_data, try_fetch_understat
    from src.utils import understat_ready_for_gw

    required_raw = [
        RAW / "fpl_players.parquet",
        RAW / "fpl_teams.parquet",
        RAW / "fpl_fixtures.parquet",
        RAW / "fpl_gameweeks.parquet",
    ]
    missing = [p for p in required_raw if not p.exists()]
    if missing:
        log.warning(f"Core raw FPL files missing ({[p.name for p in missing]}). Skipping Stage 2.")
        set_gha_output("ran", "false")
        sys.exit(0)

    players_df = pd.read_parquet(RAW / "fpl_players.parquet")
    teams_df   = pd.read_parquet(RAW / "fpl_teams.parquet")
    fixtures   = pd.read_parquet(RAW / "fpl_fixtures.parquet")
    gw_df      = pd.read_parquet(RAW / "fpl_gameweeks.parquet")

    id_map_path = PROCESSED / "player_id_map.parquet"
    existing_id_map = pd.read_parquet(id_map_path) if id_map_path.exists() else None
    us_matches_path = RAW / "understat_matches.parquet"
    existing_us_matches = pd.read_parquet(us_matches_path) if us_matches_path.exists() else None

    # Attempt optional Understat refresh (non-fatal!)
    _, us_matches, id_map, us_refreshed = try_fetch_understat(
        players_df=players_df,
        teams_df=teams_df,
        season=season,
        existing_id_map=existing_id_map,
        existing_us_matches=existing_us_matches,
        raw_dir=RAW,
        processed_dir=PROCESSED,
    )

    us_ready = us_matches is not None and understat_ready_for_gw(us_matches, fixtures, fpl_gw)

    if not needs_predictions and not (us_refreshed and us_ready):
        log.info(
            f"Understat not yet ready for GW{fpl_gw} (Opta-first predictions already live). "
            "Exiting cleanly without changes."
        )
        set_gha_output("ran", "false")
        sys.exit(0)

    log.info(
        f"Running merge + feature engineering + retrain for GW{fpl_gw} "
        f"(season {season}, understat_ready={us_ready})..."
    )
    merged = merge_data(players_df, teams_df, gw_df, id_map=id_map, us_matches=us_matches)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(PROCESSED / "merged_players.parquet", index=False)

    engineer_and_train(merged, fixtures)

    state["full_pipeline_gw"] = fpl_gw
    if us_ready:
        state["understat_gw"] = fpl_gw
    save_state(state)
    log.info(
        f"pipeline_state.json updated: full_pipeline_gw={state['full_pipeline_gw']}, "
        f"understat_gw={state['understat_gw']}"
    )
    set_gha_output("ran", "true")
    log.info("Stage 2 complete.")


if __name__ == "__main__":
    main()
