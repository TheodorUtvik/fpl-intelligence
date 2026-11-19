#!/usr/bin/env python3
"""
FPL Intelligence — Data Refresh Pipeline

Fetches the latest FPL data (primary zero-lag Opta source) + optional Understat
enrichment, updates the 1-to-1 player ID map headlessly, merges, engineers
features, retrains the XGBoost model, and saves the next-GW prediction snapshot.

Usage
-----
    python scripts/refresh_pipeline.py
"""

import asyncio
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.build_id_map import build_or_update_id_map
from src.data.fpl_client import FPLClient
from src.data.understat_client import UnderstatClient, extract_epl_teams
from src.features.engineer import FeatureEngineer
from src.models.predict import FPLPredictor
from src.utils import completeness_threshold, current_season_start_year

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

RAW         = ROOT / "data" / "raw"
PROCESSED   = ROOT / "data" / "processed"
PREDICTIONS = ROOT / "data" / "predictions"
MODELS      = ROOT / "models"

MAX_GAMEWEEK = 38
_ID_STATUS_PRIORITY = {"manual": 2, "auto": 1}


# ── Step 1: FPL ──────────────────────────────────────────────────────────────

def fetch_fpl() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Fetch players, teams, fixtures and full GW history from the FPL API."""
    log.info("=== Step 1: Fetching FPL data ===")
    client = FPLClient(request_delay=0.05)

    season   = current_season_start_year(client.get_events())
    players  = client.get_players()
    teams    = client.get_teams()
    fixtures = client.get_fixtures()

    player_ids = players["id"].tolist()
    log.info(f"  Fetching GW history for {len(player_ids)} players...")
    gw_df = client.get_all_gameweeks(player_ids)

    latest_gw = int(gw_df["round"].max()) if not gw_df.empty else "?"
    log.info(
        f"  Done — {len(players)} players, {len(gw_df)} GW rows, "
        f"latest GW: {latest_gw}, season: {season}"
    )
    return players, teams, fixtures, gw_df, season


# ── Step 2: Optional Understat enrichment ────────────────────────────────────

async def _fetch_understat_league_async(season: str) -> pd.DataFrame:
    async with UnderstatClient(concurrency=10, request_delay=0.1) as client:
        return await client.get_league_players(season=season)


async def _fetch_understat_matches_async(
    understat_ids: list[str],
    season: str,
    epl_teams: Optional[set[str]] = None,
) -> pd.DataFrame:
    async with UnderstatClient(concurrency=10, request_delay=0.1) as client:
        return await client.get_all_player_matches(
            understat_ids,
            season_filter=season,
            epl_teams=epl_teams,
        )


def _confirmed_id_map(id_map: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Filter `player_id_map` to confirmed 1-to-1 rows only (`auto` and `manual`,
    non-null `fpl_id` & `understat_id`), defensively deduplicating on `fpl_id`
    so downstream merges can never fan out or double player stats.
    """
    if id_map is None or id_map.empty:
        return pd.DataFrame(columns=["fpl_id", "understat_id"])

    required = {"fpl_id", "understat_id", "match_status"}
    if not required.issubset(id_map.columns):
        return pd.DataFrame(columns=["fpl_id", "understat_id"])

    confirmed = id_map[
        id_map["match_status"].isin(["auto", "manual"])
        & id_map["fpl_id"].notna()
        & id_map["understat_id"].notna()
    ].copy()
    if confirmed.empty:
        return pd.DataFrame(columns=["fpl_id", "understat_id"])

    confirmed["_prio"] = confirmed["match_status"].map(_ID_STATUS_PRIORITY).fillna(0)
    confirmed["_score"] = (
        pd.to_numeric(confirmed["match_score"], errors="coerce").fillna(0.0)
        if "match_score" in confirmed.columns
        else 0.0
    )
    confirmed["fpl_id"] = pd.to_numeric(confirmed["fpl_id"], errors="coerce")
    confirmed["understat_id"] = pd.to_numeric(confirmed["understat_id"], errors="coerce")
    confirmed = confirmed.dropna(subset=["fpl_id", "understat_id"])

    before = len(confirmed)
    confirmed = (
        confirmed
        .sort_values(["_prio", "_score", "understat_id"], ascending=[False, False, True])
        .drop_duplicates(subset=["fpl_id"], keep="first")
        .drop_duplicates(subset=["understat_id"], keep="first")
    )
    if len(confirmed) < before:
        log.warning(
            f"Defensively deduplicated player_id_map from {before} to {len(confirmed)} 1-to-1 rows."
        )

    return confirmed[["fpl_id", "understat_id"]].reset_index(drop=True)


def try_fetch_understat(
    players_df: pd.DataFrame,
    teams_df: pd.DataFrame,
    season: str,
    existing_id_map: Optional[pd.DataFrame] = None,
    existing_us_matches: Optional[pd.DataFrame] = None,
    raw_dir: Optional[Path] = RAW,
    processed_dir: Optional[Path] = PROCESSED,
) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame], bool]:
    """
    Attempt an optional Understat refresh.

    - Never raises: logs a warning and falls back to cached Understat data (or
      None for FPL-Opta-only mode) on any HTTP / network / parsing failure.
    - Headlessly builds/updates `player_id_map.parquet` via `build_or_update_id_map`.
    - Never overwrites existing `understat_matches.parquet` with fewer rows.

    Returns
    -------
    (us_players, us_matches, id_map, refreshed)
    """
    log.info("=== Step 2: Optional Understat enrichment ===")
    try:
        us_players = asyncio.run(_fetch_understat_league_async(season))
        if us_players.empty:
            log.warning("Understat returned 0 league players — falling back to existing data.")
            return None, existing_us_matches, existing_id_map, False

        id_map = build_or_update_id_map(
            players_df,
            us_players,
            fpl_teams=teams_df,
            existing_map=existing_id_map,
        )
        if processed_dir is not None and not id_map.empty:
            processed_dir.mkdir(parents=True, exist_ok=True)
            id_map.to_parquet(processed_dir / "player_id_map.parquet", index=False)

        confirmed = _confirmed_id_map(id_map)
        understat_ids = confirmed["understat_id"].astype(int).astype(str).tolist()
        epl_teams = extract_epl_teams(us_players)
        log.info(
            f"  Fetching Understat matches for {len(understat_ids)} confirmed players "
            f"(season {season}, {len(epl_teams)} EPL teams)..."
        )
        us_matches = asyncio.run(
            _fetch_understat_matches_async(understat_ids, season=season, epl_teams=epl_teams)
        )
        log.info(f"  Understat returned {len(us_players)} players, {len(us_matches)} EPL match rows.")

        existing_count = len(existing_us_matches) if existing_us_matches is not None else 0
        if us_matches.empty or (existing_count > 0 and len(us_matches) < existing_count):
            log.warning(
                f"Fresh Understat match count ({len(us_matches)}) is smaller than cached "
                f"({existing_count}) — keeping cached understat_matches.parquet."
            )
            return us_players, existing_us_matches, id_map, False

        if raw_dir is not None:
            raw_dir.mkdir(parents=True, exist_ok=True)
            us_players.to_parquet(raw_dir / "understat_players.parquet", index=False)
            us_matches.to_parquet(raw_dir / "understat_matches.parquet", index=False)
            log.info("  Understat data saved to data/raw/")

        return us_players, us_matches, id_map, True
    except Exception as exc:
        log.warning(
            f"Understat fetch failed ({type(exc).__name__}: {exc}) — "
            "continuing cleanly with FPL Opta + cached Understat data."
        )
        return None, existing_us_matches, existing_id_map, False


# ── Step 3: Merge ────────────────────────────────────────────────────────────

def merge_data(
    players_df: pd.DataFrame,
    teams_df: pd.DataFrame,
    gw_df: pd.DataFrame,
    id_map: Optional[pd.DataFrame] = None,
    us_matches: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Merge FPL gameweek rows with optional Understat match stats.

    - FPL native Opta `expected_goals` / `expected_assists` take precedence
      when present and non-null, falling back to Understat `xG` / `xA`.
    - `id_map` and `us_matches` are completely optional (None or empty works).
    - Defensively excludes `"review"` rows and deduplicates `id_map` on `fpl_id`
      so FPL rows are never duplicated.
    - Attaches `chance_of_playing_next_round` from `players_df` only to the
      latest round (when not already tracked per-round in `gw_df`) so current
      injuries never leak backward into historical training rows.
    """
    log.info("=== Step 3: Merging FPL + Understat ===")

    meta_cols = [c for c in ["id", "web_name", "position", "team", "now_cost"] if c in players_df.columns]
    players_meta = players_df[meta_cols].rename(columns={"id": "player_id"})
    team_name_map = dict(zip(teams_df["id"], teams_df["name"])) if not teams_df.empty else {}

    confirmed = _confirmed_id_map(id_map)
    has_understat = (
        not confirmed.empty
        and us_matches is not None
        and not us_matches.empty
        and {"understat_id", "date"}.issubset(us_matches.columns)
    )

    if has_understat:
        gw_merged = gw_df.merge(
            confirmed, left_on="player_id", right_on="fpl_id", how="left"
        ).drop(columns=["fpl_id"])
        gw_merged["understat_id"] = (
            pd.to_numeric(gw_merged["understat_id"], errors="coerce").astype("Int64")
        )

        us_clean = us_matches.copy()
        us_clean["date_only"] = pd.to_datetime(us_clean["date"], errors="coerce").dt.date
        us_stat_cols = [
            c for c in ["xG", "xA", "shots", "key_passes", "npxG", "xGChain", "xGBuildup", "time"]
            if c in us_clean.columns
        ]
        for c in us_stat_cols:
            us_clean[c] = pd.to_numeric(us_clean[c], errors="coerce").fillna(0.0)

        us_clean["understat_id"] = pd.to_numeric(us_clean["understat_id"], errors="coerce").astype("Int64")
        us_agg = (
            us_clean.dropna(subset=["understat_id", "date_only"])
            .groupby(["understat_id", "date_only"], as_index=False)[us_stat_cols]
            .sum()
            .rename(columns={"time": "us_minutes"})
        )

        gw_merged["kickoff_date"] = pd.to_datetime(gw_merged["kickoff_time"], utc=True, errors="coerce").dt.date
        merged = gw_merged.merge(
            us_agg,
            left_on=["understat_id", "kickoff_date"],
            right_on=["understat_id", "date_only"],
            how="left",
        ).drop(columns=["kickoff_date", "date_only"])
    else:
        log.info("  Understat data unavailable or empty — using FPL native stats only.")
        merged = gw_df.copy()
        merged["understat_id"] = pd.Series(pd.NA, index=merged.index, dtype="Int64")

    # Prefer FPL native Opta expected_goals / expected_assists when present and non-null
    us_xg = pd.to_numeric(merged["xG"], errors="coerce") if "xG" in merged.columns else pd.Series(float("nan"), index=merged.index)
    us_xa = pd.to_numeric(merged["xA"], errors="coerce") if "xA" in merged.columns else pd.Series(float("nan"), index=merged.index)

    if "expected_goals" in merged.columns:
        fpl_xg = pd.to_numeric(merged["expected_goals"], errors="coerce")
        merged["xG"] = fpl_xg.combine_first(us_xg).fillna(0.0)
    else:
        merged["xG"] = us_xg.fillna(0.0)

    if "expected_assists" in merged.columns:
        fpl_xa = pd.to_numeric(merged["expected_assists"], errors="coerce")
        merged["xA"] = fpl_xa.combine_first(us_xa).fillna(0.0)
    else:
        merged["xA"] = us_xa.fillna(0.0)

    # Ensure all standard Understat enrichment columns exist
    for col in ["shots", "key_passes", "npxG", "xGChain", "xGBuildup", "us_minutes"]:
        if col not in merged.columns:
            merged[col] = 0.0
        else:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)

    # Attach player metadata
    merged = merged.merge(players_meta, on="player_id", how="left")
    merged["team_name"] = merged["team"].map(team_name_map)

    # Attach current chance_of_playing_next_round only to the latest round (zero backward leakage)
    if (
        "chance_of_playing_next_round" not in merged.columns
        and "chance_of_playing_next_round" in players_df.columns
        and not merged.empty
    ):
        latest_round = merged["round"].max()
        avail_map = dict(
            zip(
                players_df["id"],
                pd.to_numeric(players_df["chance_of_playing_next_round"], errors="coerce").fillna(100.0),
            )
        )
        merged["chance_of_playing_next_round"] = 100.0
        is_latest = merged["round"] == latest_round
        merged.loc[is_latest, "chance_of_playing_next_round"] = (
            merged.loc[is_latest, "player_id"].map(avail_map).fillna(100.0)
        )

    xg_cov = (merged["xG"] > 0).mean() * 100 if not merged.empty else 0.0
    log.info(f"  Merged shape: {merged.shape}  |  xG>0 coverage: {xg_cov:.1f}%")
    return merged


# ── Steps 4 + 5 + 6: Features + Model + Snapshot ─────────────────────────────

def determine_latest_complete_gw(
    features: pd.DataFrame,
    fixtures_df: Optional[pd.DataFrame] = None,
) -> Optional[int]:
    """
    Determine the latest complete gameweek robustly, handling Blank GWs
    without letting a partial/in-progress GW slip through.
    """
    if features is None or features.empty or "round" not in features.columns:
        return None

    counts = features.groupby("round").size()
    if counts.empty:
        return None

    # Primary: use official fixture finished flags when available
    if (
        fixtures_df is not None
        and not fixtures_df.empty
        and {"event", "finished"}.issubset(fixtures_df.columns)
    ):
        valid_fix = fixtures_df.dropna(subset=["event"]).copy()
        valid_fix["event"] = pd.to_numeric(valid_fix["event"], errors="coerce")
        valid_fix = valid_fix.dropna(subset=["event"])
        if not valid_fix.empty:
            valid_fix["event"] = valid_fix["event"].astype(int)
            valid_fix["finished"] = valid_fix["finished"].fillna(False).astype(bool)
            gw_done = valid_fix.groupby("event")["finished"].all()
            finished_events = set(gw_done[gw_done].index.tolist())
            present_finished = sorted(r for r in counts.index if int(r) in finished_events)
            median_size = counts.median()
            if present_finished:
                # Guard against corrupted partial fetches on real-size pools
                if median_size >= 100:
                    min_ok = int(median_size * 0.5)
                    present_finished = [r for r in present_finished if counts[r] >= min_ok]
                if present_finished:
                    return int(max(present_finished))

    # Fallback: dynamic pool-size completeness threshold
    threshold = completeness_threshold(counts)
    complete = counts[counts >= threshold].index
    if complete.empty:
        return None
    return int(complete.max())


def engineer_and_train(
    merged_df: pd.DataFrame,
    fixtures_df: pd.DataFrame,
    features_only: bool = False,
    processed_dir: Path = PROCESSED,
    models_dir: Path = MODELS,
    predictions_dir: Path = PREDICTIONS,
) -> dict:
    """
    Run FeatureEngineer, optionally retrain XGBoost, and save the next-GW
    prediction snapshot (capped at GW 38).
    """
    log.info("=== Step 4: Feature engineering ===")
    eng = FeatureEngineer()
    features = eng.fit_transform(merged_df, fixtures_df)
    processed_dir.mkdir(parents=True, exist_ok=True)
    features.to_parquet(processed_dir / "features.parquet", index=False)

    latest_gw = determine_latest_complete_gw(features, fixtures_df)
    if features_only:
        log.info(f"  Features saved ({features.shape}); --features-only active, skipping training.")
        return {"features_shape": features.shape, "latest_gw": latest_gw, "trained": False, "predict_gw": None}

    if latest_gw is None:
        log.warning("No complete GW found. Skipping model training and prediction snapshot.")
        return {"features_shape": features.shape, "latest_gw": None, "trained": False, "predict_gw": None}

    predict_gw = latest_gw + 1
    log.info(
        f"  Features saved: {features.shape}  |  latest complete GW: {latest_gw}  →  target GW: {predict_gw}"
    )

    log.info("=== Step 5: Retraining model ===")
    train_df = (
        features[features["round"] < latest_gw]
        .dropna(subset=["pts_next_gw"])
        .copy()
    )
    if train_df.empty:
        log.warning(
            "  Training set is empty after leakage guard (round < latest_complete_gw, non-null target). "
            "Skipping model training and snapshot."
        )
        return {"features_shape": features.shape, "latest_gw": latest_gw, "trained": False, "predict_gw": None}

    inference_df = features[features["round"] == latest_gw].copy()
    log.info(
        f"  Training rows: {len(train_df)} (rounds < {latest_gw}) "
        f"| Inference rows: {len(inference_df)} (round == {latest_gw})"
    )
    predictor = FPLPredictor(models_dir=models_dir)
    predictor.train(train_df)
    predictor.save()
    log.info("  Model saved.")

    if predict_gw > MAX_GAMEWEEK:
        log.info(
            f"=== Step 6: Season complete (latest_gw={latest_gw} >= {MAX_GAMEWEEK}) — "
            f"skipping prediction snapshot (no GW{predict_gw}). ==="
        )
        return {"features_shape": features.shape, "latest_gw": latest_gw, "trained": True, "predict_gw": None}

    log.info("=== Step 6: Saving prediction snapshot ===")
    snapshot_path = predictions_dir / f"gw{predict_gw}.parquet"
    if snapshot_path.exists():
        log.info(f"  Snapshot for GW{predict_gw} already exists — overwriting.")

    inference_df["predicted_pts"] = predictor.predict(inference_df)
    inference_df["predict_gw"] = predict_gw

    predictions_dir.mkdir(parents=True, exist_ok=True)
    inference_df.to_parquet(snapshot_path, index=False)
    log.info(
        f"  Prediction snapshot saved → {snapshot_path} ({len(inference_df)} players)"
    )
    return {"features_shape": features.shape, "latest_gw": latest_gw, "trained": True, "predict_gw": predict_gw}


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("=" * 60)
    log.info("FPL Intelligence — Data Refresh Pipeline")
    log.info("=" * 60)

    id_map_path = PROCESSED / "player_id_map.parquet"
    existing_id_map = pd.read_parquet(id_map_path) if id_map_path.exists() else None
    us_matches_path = RAW / "understat_matches.parquet"
    existing_us_matches = pd.read_parquet(us_matches_path) if us_matches_path.exists() else None

    # Step 1 — FPL (primary zero-lag source)
    players, teams, fixtures, gw_df, season = fetch_fpl()
    RAW.mkdir(parents=True, exist_ok=True)
    players.to_parquet(RAW / "fpl_players.parquet", index=False)
    teams.to_parquet(RAW / "fpl_teams.parquet", index=False)
    fixtures.to_parquet(RAW / "fpl_fixtures.parquet", index=False)
    gw_df.to_parquet(RAW / "fpl_gameweeks.parquet", index=False)
    log.info("  FPL data saved to data/raw/")

    # Step 2 — Optional Understat enrichment (non-blocking)
    _, us_matches, id_map, _ = try_fetch_understat(
        players_df=players,
        teams_df=teams,
        season=season,
        existing_id_map=existing_id_map,
        existing_us_matches=existing_us_matches,
        raw_dir=RAW,
        processed_dir=PROCESSED,
    )

    # Step 3 — Merge
    merged = merge_data(players, teams, gw_df, id_map=id_map, us_matches=us_matches)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(PROCESSED / "merged_players.parquet", index=False)
    log.info("  Merged data saved to data/processed/")

    # Steps 4 + 5 + 6 — Features + Model + Snapshot
    engineer_and_train(merged, fixtures)

    log.info("=" * 60)
    log.info("Pipeline complete.")
    log.info("Restart the Dash app to serve fresh predictions.")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
