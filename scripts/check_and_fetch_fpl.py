#!/usr/bin/env python3
"""
Stage 1 — FPL data fetch + zero-lag Opta-first pipeline.

Checks if the latest finished & data-checked FPL gameweek has not yet been
fetched. If so:
  1. Fetches and validates all FPL raw data (including native Opta xG/xA).
  2. Saves raw FPL parquets and updates pipeline_state.json.
  3. Immediately runs the FPL-Opta-first pipeline (with optional, non-fatal
     Understat enrichment) so next-GW predictions are published with zero lag.

Exits cleanly with no changes if there is nothing to do.

Usage:
    python scripts/check_and_fetch_fpl.py [--fetch-only]
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.fpl_client import FPLClient
from src.utils import (
    archive_season,
    current_season_start_year,
    season_label,
    understat_ready_for_gw,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

RAW        = ROOT / "data" / "raw"
PROCESSED  = ROOT / "data" / "processed"
STATE_FILE = ROOT / "data" / "pipeline_state.json"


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


def get_finished_gw(events: pd.DataFrame) -> int | None:
    """
    Return the highest gameweek ID that is finished and data-checked,
    falling back gracefully to `finished == True` if `data_checked` is absent.
    """
    if events is None or events.empty or "finished" not in events.columns:
        return None
    finished_mask = events["finished"].fillna(False).astype(bool)
    if "data_checked" in events.columns and events["data_checked"].notna().any():
        checked_mask = events["data_checked"].fillna(False).astype(bool)
        ready = events[finished_mask & checked_mask]
    else:
        ready = events[finished_mask]
    if ready.empty:
        return None
    return int(ready["id"].max())


def validate_fpl_fetch(
    players: pd.DataFrame,
    teams: pd.DataFrame,
    fixtures: pd.DataFrame,
    gw_df: pd.DataFrame,
    finished_gw: int,
    existing_gw_rows: int = 0,
) -> None:
    """
    Validate freshly fetched FPL DataFrames before overwriting local parquets.
    Raises ValueError on empty, partial, or unexpectedly truncated data.
    """
    if players.empty or teams.empty or fixtures.empty or gw_df.empty:
        raise ValueError(
            f"Incomplete FPL fetch (players={len(players)}, teams={len(teams)}, "
            f"fixtures={len(fixtures)}, gameweeks={len(gw_df)})."
        )
    if "round" not in gw_df.columns or (gw_df["round"] == finished_gw).sum() == 0:
        raise ValueError(f"Fetched fpl_gameweeks contains 0 rows for finished GW{finished_gw}.")
    if existing_gw_rows > 0 and len(gw_df) < int(existing_gw_rows * 0.9):
        raise ValueError(
            f"Fetched fpl_gameweeks shrank unexpectedly ({len(gw_df)} < 90% of {existing_gw_rows})."
        )


def check_season_rollover(state: dict, events: pd.DataFrame) -> tuple[dict, bool]:
    """
    Detect a season change (or first-run migration of an un-seasoned state
    file) and archive the previous season's data before resetting counters.
    Returns (possibly updated state, whether a rollover was performed).
    """
    new_season = current_season_start_year(events)
    if state.get("season") == new_season:
        return state, False

    old_label = season_label(state["season"]) if state.get("season") else "2025-26"
    log.info(
        f"Season change detected: {state.get('season')!r} -> {new_season!r} "
        f"({season_label(new_season)}). Archiving {old_label}..."
    )
    archive_season(ROOT, old_label)

    state = {
        "season": new_season,
        "fpl_fetched_gw": 0,
        "fpl_fetched_at": None,
        "full_pipeline_gw": 0,
        "understat_gw": 0,
    }
    save_state(state)
    log.info(f"pipeline_state.json reset for season {season_label(new_season)}.")
    return state, True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Only fetch & save raw FPL parquets without running the Opta-first training pipeline.",
    )
    args = parser.parse_args()

    log.info("=== Stage 1: FPL completeness check ===")

    state  = load_state()
    client = FPLClient(request_delay=0.05)
    events = client.get_events()

    state, rolled_over = check_season_rollover(state, events)
    set_gha_output("rollover", "true" if rolled_over else "false")
    log.info(
        f"State: season={state['season']}, fpl_fetched_gw={state['fpl_fetched_gw']}, "
        f"full_pipeline_gw={state['full_pipeline_gw']}, understat_gw={state.get('understat_gw', 0)}"
    )

    finished_gw = client.get_latest_finished_gw(events)

    if finished_gw is None:
        log.info("No finished & data-checked GW found. Nothing to do.")
        set_gha_output("fetched", "false")
        sys.exit(0)

    if finished_gw <= state["fpl_fetched_gw"]:
        log.info(f"GW{finished_gw} already fetched. Nothing to do.")
        set_gha_output("fetched", "false")
        sys.exit(0)

    log.info(f"New finished GW detected: GW{finished_gw}. Fetching FPL data...")

    players  = client.get_players()
    teams    = client.get_teams()
    fixtures = client.get_fixtures()
    log.info(f"  Fetching GW history for {len(players)} players...")
    gw_df    = client.get_all_gameweeks(players["id"].tolist())

    existing_gw_path = RAW / "fpl_gameweeks.parquet"
    existing_gw_rows = (
        len(pd.read_parquet(existing_gw_path))
        if (existing_gw_path.exists() and not rolled_over)
        else 0
    )
    validate_fpl_fetch(players, teams, fixtures, gw_df, finished_gw, existing_gw_rows=existing_gw_rows)

    RAW.mkdir(parents=True, exist_ok=True)
    players.to_parquet(RAW / "fpl_players.parquet",   index=False)
    teams.to_parquet(RAW / "fpl_teams.parquet",       index=False)
    fixtures.to_parquet(RAW / "fpl_fixtures.parquet", index=False)
    gw_df.to_parquet(RAW / "fpl_gameweeks.parquet",   index=False)
    log.info("  FPL data validated and saved to data/raw/")

    state["fpl_fetched_gw"] = finished_gw
    state["fpl_fetched_at"] = datetime.now(timezone.utc).isoformat()
    save_state(state)
    log.info(f"  pipeline_state.json updated: fpl_fetched_gw={finished_gw}")

    if not args.fetch_only:
        log.info("=== Running zero-lag FPL-Opta-first pipeline ===")
        from scripts.refresh_pipeline import engineer_and_train, merge_data, try_fetch_understat

        id_map_path = PROCESSED / "player_id_map.parquet"
        existing_id_map = pd.read_parquet(id_map_path) if id_map_path.exists() else None
        us_matches_path = RAW / "understat_matches.parquet"
        existing_us_matches = pd.read_parquet(us_matches_path) if us_matches_path.exists() else None

        _, us_matches, id_map, us_refreshed = try_fetch_understat(
            players_df=players,
            teams_df=teams,
            season=state["season"],
            existing_id_map=existing_id_map,
            existing_us_matches=existing_us_matches,
            raw_dir=RAW,
            processed_dir=PROCESSED,
        )

        merged = merge_data(players, teams, gw_df, id_map=id_map, us_matches=us_matches)
        PROCESSED.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(PROCESSED / "merged_players.parquet", index=False)

        summary = engineer_and_train(merged, fixtures)
        if summary.get("trained") or finished_gw <= 1:
            state["full_pipeline_gw"] = finished_gw
        if us_refreshed and understat_ready_for_gw(us_matches, fixtures, finished_gw):
            state["understat_gw"] = finished_gw
        save_state(state)
        log.info(
            f"  Zero-lag pipeline complete: full_pipeline_gw={state['full_pipeline_gw']}, "
            f"understat_gw={state['understat_gw']}"
        )

    set_gha_output("fetched", "true")
    log.info("Stage 1 complete.")


if __name__ == "__main__":
    main()
