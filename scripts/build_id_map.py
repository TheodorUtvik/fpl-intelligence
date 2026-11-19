#!/usr/bin/env python3
"""
Build or update the FPL <-> Understat player ID map for the current season.

Strategy
--------
- Normalise both player names (HTML unescape, strip accents/diacritics, fold
  hyphens/apostrophes to spaces, collapse whitespace, lowercase) and club names
  (via TEAM_ALIASES covering 2025/26 & 2026/27 Premier League clubs).
- Strongly prefer / require same-team matches when team metadata is available,
  eliminating cross-club collisions (e.g. Fulham's Kevin vs Brentford's Kevin
  Schade, or Ipswich's Ouattara vs Brentford's Dango Ouattara).
- Check normalised MANUAL_OVERRIDES first, then exact same-team full_name or
  web_name matches, then same-team fuzzy matching via rapidfuzz.
- Enforce strict 1-to-1 uniqueness on `fpl_id` (resolving collisions by
  manual > match_score > exact team match) so no FPL player can ever receive
  duplicated rows in downstream merges.
- Only `"auto"` and `"manual"` rows (with non-null `fpl_id`) are used in
  automatic merges; `"review"` rows are never auto-merged.

Usage
-----
    python scripts/build_id_map.py [--season 2026]
"""

import argparse
import asyncio
import html
import logging
import re
import sys
import unicodedata
from pathlib import Path
from typing import Optional

import pandas as pd
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.understat_client import UnderstatClient  # noqa: E402
from src.utils import current_season_start_year  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Canonical club-name mapping across FPL and Understat (2024/25, 2025/26, 2026/27+)
TEAM_ALIASES: dict[str, str] = {
    "arsenal": "arsenal",
    "ars": "arsenal",
    "aston villa": "aston villa",
    "avl": "aston villa",
    "bournemouth": "bournemouth",
    "afc bournemouth": "bournemouth",
    "bou": "bournemouth",
    "brentford": "brentford",
    "bre": "brentford",
    "brighton": "brighton",
    "brighton and hove albion": "brighton",
    "brighton & hove albion": "brighton",
    "bha": "brighton",
    "burnley": "burnley",
    "bur": "burnley",
    "chelsea": "chelsea",
    "che": "chelsea",
    "coventry": "coventry",
    "coventry city": "coventry",
    "cov": "coventry",
    "crystal palace": "crystal palace",
    "cry": "crystal palace",
    "everton": "everton",
    "eve": "everton",
    "fulham": "fulham",
    "ful": "fulham",
    "hull": "hull",
    "hull city": "hull",
    "hul": "hull",
    "ipswich": "ipswich",
    "ipswich town": "ipswich",
    "ips": "ipswich",
    "leeds": "leeds",
    "leeds united": "leeds",
    "lee": "leeds",
    "leicester": "leicester",
    "leicester city": "leicester",
    "lei": "leicester",
    "liverpool": "liverpool",
    "liv": "liverpool",
    "luton": "luton",
    "luton town": "luton",
    "lut": "luton",
    "man city": "manchester city",
    "manchester city": "manchester city",
    "mci": "manchester city",
    "man utd": "manchester united",
    "man united": "manchester united",
    "manchester united": "manchester united",
    "mun": "manchester united",
    "newcastle": "newcastle",
    "newcastle united": "newcastle",
    "new": "newcastle",
    "nott m forest": "nottingham forest",
    "nottm forest": "nottingham forest",
    "nottingham forest": "nottingham forest",
    "nfo": "nottingham forest",
    "sheffield utd": "sheffield united",
    "sheffield united": "sheffield united",
    "shu": "sheffield united",
    "southampton": "southampton",
    "sou": "southampton",
    "spurs": "tottenham",
    "tottenham": "tottenham",
    "tottenham hotspur": "tottenham",
    "tot": "tottenham",
    "sunderland": "sunderland",
    "sun": "sunderland",
    "west ham": "west ham",
    "west ham united": "west ham",
    "whu": "west ham",
    "wolves": "wolves",
    "wolverhampton wanderers": "wolves",
    "wol": "wolves",
}

# Format: {understat_name: fpl_full_name}. Both sides are normalised before lookup
# (accents stripped, HTML entities unescaped, apostrophes/hyphens folded).
MANUAL_OVERRIDES: dict[str, str] = {
    "Alisson":              "Alisson Becker",
    "Casemiro":             "Carlos Henrique Casimiro",
    "Richarlison":          "Richarlison de Andrade",
    "Evanilson":            "Francisco Evanilson de Lima Barbosa",
    "Joelinton":            "Joelinton Cassio Apolinario de Lira",
    "Estêvão":              "Estevao Almeida de Oliveira Goncalves",
    "Rodri":                "Rodrigo Hernandez Cascante",
    "Gabriel":              "Gabriel dos Santos Magalhaes",
    "Thiago":               "Igor Thiago Nascimento Rodrigues",
    "Murillo":              "Murillo Costa dos Santos",
    "Reinildo":             "Reinildo Mandava",
    "Toti":                 "Toti Gomes",
    "Rayan":                "Rayan Vitor Simplicio Rocha",
    "André":                "Andre Trindade da Costa Neto",
    "Ben White":            "Benjamin White",
    "Matthew Cash":         "Matty Cash",
    "Valentino Livramento": "Tino Livramento",
    "Max Kilman":           "Maximilian Kilman",
    "Bruno Fernandes":      "Bruno Borges Fernandes",
    "Destiny Udogie":       "Iyenoma Udogie",
    "Iyenoma Destiny Udogie": "Destiny Udogie",
    "Amad Diallo Traore":   "Amad Diallo",
    "Pape Sarr":            "Pape Matar Sarr",
    "Tomas Soucek":         "Tomas Soucek",
    "Pedro Neto":           "Pedro Lomba Neto",
    "Diogo Dalot":          "Diogo Dalot Teixeira",
    "Alejandro Garnacho":   "Alejandro Garnacho Ferreyra",
    "Rodrigo Muniz":        "Rodrigo Muniz Carvalho",
    "Jun'ai Byfield":       "Jun'ai Byfield",
    "Nico O'Reilly":        "Nico O'Reilly",
    "Matt O'Riley":         "Matt O'Riley",
    "Jake O'Brien":         "Jake O'Brien",
    "Luke O'Nien":          "Luke O'Nien",
    "Costinha":             "Joao Pedro Loureiro da Costa",
    "Kevin":                "Kevin Santos Lopes de Macedo",
}

_STATUS_PRIORITY = {"manual": 2, "auto": 1, "review": 0, "no_match": -1}


def normalize_name(name: str) -> str:
    """Lowercase, unescape HTML, strip accents, fold hyphens/apostrophes/punctuation to single spaces."""
    if not isinstance(name, str):
        return ""
    name = html.unescape(name)
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")
    name = name.replace("-", " ").replace("'", " ").replace(".", " ")
    name = re.sub(r"\s+", " ", name)
    return name.lower().strip()


def normalize_team(team_name: str) -> str:
    """Map an FPL or Understat club name to a canonical lowercase identifier."""
    norm = normalize_name(team_name)
    return TEAM_ALIASES.get(norm, norm)


def parse_understat_teams(team_title: object) -> set[str]:
    """Parse Understat's possibly comma-separated `team_title` into canonical team keys."""
    if not isinstance(team_title, str) or not team_title.strip():
        return set()
    return {
        normalize_team(part)
        for part in team_title.split(",")
        if part.strip()
    }


def _score_candidate(u_norm: str, full_norm: str, web_norm: str) -> float:
    """
    Compute a similarity score in [0, 100] between an Understat player name
    and an FPL candidate's full_name / web_name.

    Avoids the `partial_ratio` single-token substring trap (where "kevin"
    scores 100 against "kevin schade") by using exact matching for web_name
    and token-aware ratios for full_name.
    """
    if not u_norm:
        return 0.0
    if u_norm == full_norm or (web_norm and u_norm == web_norm):
        return 100.0

    scores = [
        fuzz.token_set_ratio(u_norm, full_norm),
        fuzz.token_sort_ratio(u_norm, full_norm),
    ]
    if web_norm:
        scores.append(fuzz.ratio(u_norm, web_norm))
        # Only use token_set_ratio on web_name when both have multiple tokens
        if len(u_norm.split()) >= 2 and len(web_norm.split()) >= 2:
            scores.append(fuzz.token_set_ratio(u_norm, web_norm))
    if len(u_norm.split()) >= 2:
        scores.append(fuzz.partial_ratio(u_norm, full_norm))

    return float(max(scores))


def _deduplicate_fpl_ids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enforce strict 1-to-1 uniqueness on `fpl_id`.

    If multiple Understat rows map to the same `fpl_id`, retain only the single
    best match ordered by: manual > highest match_score > exact team match >
    lowest understat_id. Demote any losing row to `match_status='no_match'`
    with `fpl_id=None`.
    """
    if df.empty or "fpl_id" not in df.columns:
        return df

    out = df.copy()
    has_match = out["fpl_id"].notna() & out["match_status"].isin(["manual", "auto", "review"])
    matched = out[has_match].copy()
    if matched.empty or not matched["fpl_id"].duplicated().any():
        return out

    matched["_prio"] = matched["match_status"].map(_STATUS_PRIORITY).fillna(-1)
    matched["_score"] = pd.to_numeric(matched["match_score"], errors="coerce").fillna(0.0)
    matched["_team_ok"] = matched.get("team_match", pd.Series(False, index=matched.index)).astype(int)
    matched["_uid"] = pd.to_numeric(matched["understat_id"], errors="coerce").fillna(0)

    matched = matched.sort_values(
        by=["_prio", "_score", "_team_ok", "_uid"],
        ascending=[False, False, False, True],
    )
    loser_idx = matched.index[matched["fpl_id"].duplicated(keep="first")]

    if len(loser_idx) > 0:
        for idx in loser_idx:
            log.warning(
                f"Resolved fpl_id={out.loc[idx, 'fpl_id']} collision: demoting "
                f"understat_id={out.loc[idx, 'understat_id']} ({out.loc[idx, 'understat_name']!r}) "
                f"to no_match."
            )
        out.loc[loser_idx, "fpl_id"] = pd.NA
        out.loc[loser_idx, "fpl_name"] = None
        out.loc[loser_idx, "match_status"] = "no_match"

    return out


def build_id_map(
    fpl_players: pd.DataFrame,
    understat_players: pd.DataFrame,
    fpl_teams: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Match each Understat player to at most one FPL player, preferring /
    requiring same-team matches when team metadata is available.

    Returns a DataFrame with one row per Understat player: understat_id,
    understat_name, fpl_id, fpl_name, match_score, match_status.
    """
    if understat_players is None or understat_players.empty or fpl_players is None or fpl_players.empty:
        return pd.DataFrame(
            columns=["understat_id", "understat_name", "fpl_id", "fpl_name", "match_score", "match_status"]
        )

    fpl = fpl_players.copy()
    first = fpl["first_name"].fillna("").astype(str) if "first_name" in fpl.columns else ""
    second = fpl["second_name"].fillna("").astype(str) if "second_name" in fpl.columns else ""
    if isinstance(first, str) and isinstance(second, str):
        fpl["full_name"] = fpl["web_name"].fillna("").astype(str)
    else:
        fpl["full_name"] = (first + " " + second).str.strip()

    fpl["full_norm"] = fpl["full_name"].map(normalize_name)
    fpl["web_norm"] = (
        fpl["web_name"].fillna("").astype(str).map(normalize_name)
        if "web_name" in fpl.columns
        else ""
    )

    # Build canonical team column for FPL players when team metadata is available
    has_team_info = False
    if fpl_teams is not None and not fpl_teams.empty and "team" in fpl.columns:
        team_id_to_norm = {
            row["id"]: normalize_team(row["name"])
            for _, row in fpl_teams.iterrows()
        }
        fpl["team_norm"] = fpl["team"].map(team_id_to_norm).fillna("")
        has_team_info = True
    elif "team_name" in fpl.columns:
        fpl["team_norm"] = fpl["team_name"].fillna("").astype(str).map(normalize_team)
        has_team_info = fpl["team_norm"].ne("").any()
    else:
        fpl["team_norm"] = ""

    known_fpl_teams = set(fpl.loc[fpl["team_norm"] != "", "team_norm"].unique())

    # Normalise both sides of MANUAL_OVERRIDES
    norm_overrides: dict[str, str] = {
        normalize_name(k): normalize_name(v)
        for k, v in MANUAL_OVERRIDES.items()
    }

    def _lookup_manual(target_norm: str, pool: pd.DataFrame) -> Optional[pd.Series]:
        hits = pool[pool["full_norm"] == target_norm]
        if not hits.empty:
            return hits.iloc[0]
        hits = pool[pool["web_norm"] == target_norm]
        if not hits.empty:
            return hits.iloc[0]
        return None

    def _best_in_pool(u_norm: str, pool: pd.DataFrame) -> tuple[Optional[pd.Series], float]:
        if pool.empty:
            return None, 0.0
        best_row = None
        best_score = -1.0
        for _, cand in pool.iterrows():
            s = _score_candidate(u_norm, cand["full_norm"], cand["web_norm"])
            if s > best_score:
                best_score = s
                best_row = cand
        return best_row, best_score

    records = []
    for _, row in understat_players.iterrows():
        u_name = str(row["player_name"])
        u_id = int(row["id"])
        u_norm = normalize_name(u_name)
        u_teams = parse_understat_teams(row.get("team_title")) if "team_title" in understat_players.columns else set()

        use_team_filter = has_team_info and bool(u_teams & known_fpl_teams)
        same_team_pool = fpl[fpl["team_norm"].isin(u_teams)] if use_team_filter else pd.DataFrame()

        matched_row: Optional[pd.Series] = None
        score: float = 0.0
        status: str = "no_match"
        team_match: bool = False

        # 1. Normalised manual override (prefer same-team hit first)
        if u_norm in norm_overrides:
            target_norm = norm_overrides[u_norm]
            if not same_team_pool.empty:
                matched_row = _lookup_manual(target_norm, same_team_pool)
                if matched_row is not None:
                    team_match = True
            if matched_row is None and not use_team_filter:
                matched_row = _lookup_manual(target_norm, fpl)
            elif matched_row is None:
                # If the manual override exists in FPL on another team, only accept
                # if no exact same-team match exists for this player.
                cand_global = _lookup_manual(target_norm, fpl)
                same_best, same_score = _best_in_pool(u_norm, same_team_pool)
                if same_best is not None and same_score >= 95.0:
                    matched_row = same_best
                    score = same_score
                    status = "auto"
                    team_match = True
                elif cand_global is not None:
                    matched_row = cand_global
                    team_match = False

            if matched_row is not None and status == "no_match":
                score = 100.0
                status = "manual"

        # 2. Same-team matching (strictly preferred whenever club metadata matches)
        if status == "no_match":
            if use_team_filter:
                best_row, best_score = _best_in_pool(u_norm, same_team_pool)
                matched_row = best_row
                score = best_score
                team_match = True
                if score >= 85.0:
                    status = "auto"
                elif score >= 70.0:
                    status = "review"
                else:
                    # Only fall back to cross-team if an exact full-name match exists
                    # (e.g. very recent transfer not yet reflected in team_title).
                    exact_global = fpl[fpl["full_norm"] == u_norm]
                    if len(exact_global) == 1:
                        matched_row = exact_global.iloc[0]
                        score = 95.0
                        status = "auto"
                        team_match = False
                    else:
                        matched_row = None
                        status = "no_match"
            else:
                best_row, best_score = _best_in_pool(u_norm, fpl)
                matched_row = best_row
                score = best_score
                team_match = False
                if score >= 85.0:
                    status = "auto"
                elif score >= 70.0:
                    status = "review"
                else:
                    matched_row = None
                    status = "no_match"

        fpl_id = int(matched_row["id"]) if matched_row is not None and status != "no_match" else pd.NA
        fpl_name = str(matched_row["full_name"]) if matched_row is not None and status != "no_match" else None

        records.append({
            "understat_id": u_id,
            "understat_name": u_name,
            "fpl_id": fpl_id,
            "fpl_name": fpl_name,
            "match_score": float(score),
            "match_status": status,
            "team_match": team_match,
        })

    result = pd.DataFrame(records)
    result = _deduplicate_fpl_ids(result)
    result["fpl_id"] = pd.to_numeric(result["fpl_id"], errors="coerce").astype("Int64")
    return result[
        ["understat_id", "understat_name", "fpl_id", "fpl_name", "match_score", "match_status"]
    ].reset_index(drop=True)


def build_or_update_id_map(
    fpl_players: pd.DataFrame,
    understat_players: pd.DataFrame,
    fpl_teams: Optional[pd.DataFrame] = None,
    existing_map: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build or refresh `player_id_map` headlessly (e.g. on season rollover or
    mid-season signings).

    Preserves any valid hand-curated `"manual"` entries from `existing_map`
    whose `understat_id` and `fpl_id` exist in the current season's pools,
    re-computes all remaining entries with team-aware matching, and enforces
    strict 1-to-1 uniqueness on `fpl_id`.
    """
    fresh = build_id_map(fpl_players, understat_players, fpl_teams=fpl_teams)
    if fresh.empty or existing_map is None or existing_map.empty:
        return fresh

    valid_fpl_ids = set(pd.to_numeric(fpl_players["id"], errors="coerce").dropna().astype(int))
    existing_manual = existing_map[
        (existing_map.get("match_status") == "manual")
        & existing_map["fpl_id"].notna()
        & existing_map["understat_id"].notna()
    ].copy()

    if existing_manual.empty:
        return fresh

    existing_manual["understat_id"] = pd.to_numeric(existing_manual["understat_id"], errors="coerce").astype("Int64")
    existing_manual["fpl_id"] = pd.to_numeric(existing_manual["fpl_id"], errors="coerce").astype("Int64")
    existing_manual = existing_manual[existing_manual["fpl_id"].isin(valid_fpl_ids)]

    if existing_manual.empty:
        return fresh

    manual_lookup = existing_manual.drop_duplicates("understat_id").set_index("understat_id")
    out = fresh.copy()
    out["team_match"] = True
    for idx, row in out.iterrows():
        uid = row["understat_id"]
        if row["match_status"] != "manual" and uid in manual_lookup.index:
            prev = manual_lookup.loc[uid]
            out.loc[idx, "fpl_id"] = int(prev["fpl_id"])
            out.loc[idx, "fpl_name"] = prev.get("fpl_name")
            out.loc[idx, "match_score"] = 100.0
            out.loc[idx, "match_status"] = "manual"

    out = _deduplicate_fpl_ids(out)
    out["fpl_id"] = pd.to_numeric(out["fpl_id"], errors="coerce").astype("Int64")
    return out[
        ["understat_id", "understat_name", "fpl_id", "fpl_name", "match_score", "match_status"]
    ].reset_index(drop=True)


async def _fetch_understat_players(season: str) -> pd.DataFrame:
    async with UnderstatClient() as client:
        return await client.get_league_players(season=season)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--season", default=None,
        help="Season start year, e.g. 2026 (default: derived from the FPL API)",
    )
    args = parser.parse_args()

    fpl_path = RAW / "fpl_players.parquet"
    if not fpl_path.exists():
        log.error(f"{fpl_path} not found. Run check_and_fetch_fpl.py first.")
        sys.exit(1)
    fpl_players = pd.read_parquet(fpl_path)

    teams_path = RAW / "fpl_teams.parquet"
    fpl_teams = pd.read_parquet(teams_path) if teams_path.exists() else None

    if args.season:
        season = args.season
    else:
        from src.data.fpl_client import FPLClient
        season = current_season_start_year(FPLClient().get_events())
    log.info(f"Building ID map for season {season}...")

    us_path = RAW / "understat_players.parquet"
    if us_path.exists():
        log.info(f"Using cached {us_path}")
        understat_players = pd.read_parquet(us_path)
    else:
        log.info("Fetching Understat season totals...")
        understat_players = asyncio.run(_fetch_understat_players(season))
        RAW.mkdir(parents=True, exist_ok=True)
        understat_players.to_parquet(us_path, index=False)

    existing_path = PROCESSED / "player_id_map.parquet"
    existing_map = pd.read_parquet(existing_path) if existing_path.exists() else None

    id_map = build_or_update_id_map(
        fpl_players,
        understat_players,
        fpl_teams=fpl_teams,
        existing_map=existing_map,
    )

    counts = id_map["match_status"].value_counts()
    log.info("=== Matching results ===")
    for status in ["auto", "manual", "review", "no_match"]:
        log.info(f"  {status:10s}: {counts.get(status, 0)}")

    review = id_map[id_map["match_status"] == "review"]
    if not review.empty:
        log.warning(f"{len(review)} players need manual review (excluded from auto-merges):")
        for _, r in review.sort_values("match_score", ascending=False).iterrows():
            log.warning(f"    {r['understat_name']!r} -> {r['fpl_name']!r} (score {r['match_score']:.1f})")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED / "player_id_map.parquet"
    id_map.to_parquet(out_path, index=False)
    log.info(f"Saved {out_path} ({len(id_map)} rows).")


if __name__ == "__main__":
    main()
