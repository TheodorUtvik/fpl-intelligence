"""
Understat async client.

Wraps Understat's XHR GET endpoints:

  GET /getLeagueData/EPL/{season}
    → season totals per player (xG, xA, shots, key_passes, etc.) under `"players"`

  GET /getPlayerData/{id}
    → match-by-match breakdown for one player across all seasons under `"matches"`

Usage
-----
    import asyncio
    from src.data.understat_client import UnderstatClient

    # `season` is the season's start year (e.g. "2026" for 2026/27) — derive
    # it with src.utils.current_season_start_year() rather than hardcoding it.
    async def main(season: str):
        async with UnderstatClient() as client:
            players_df = await client.get_league_players(season=season)
            matches_df = await client.get_all_player_matches(
                players_df["id"].tolist(), season_filter=season
            )

    asyncio.run(main("2026"))
"""

import asyncio
import json
import logging
import ssl
from typing import Optional

import aiohttp
import certifi
import pandas as pd

logger = logging.getLogger(__name__)

BASE_URL = "https://understat.com"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "X-Requested-With": "XMLHttpRequest",
    "Accept": "application/json, text/javascript, */*; q=0.01",
}

NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404, 405, 410}

# Columns to keep from season totals
PLAYER_COLS = [
    "id", "player_name",
    "games", "time",
    "goals", "xG",
    "assists", "xA",
    "shots", "key_passes",
    "npg", "npxG",
    "xGChain", "xGBuildup",
    "yellow_cards", "red_cards",
    "position", "team_title",
]

# Columns to keep from per-match history
MATCH_COLS = [
    "understat_id",   # added programmatically
    "date", "season",
    "h_team", "a_team",
    "h_goals", "a_goals",
    "goals", "xG",
    "assists", "xA",
    "shots", "key_passes",
    "npg", "npxG",
    "xGChain", "xGBuildup",
    "time",       # minutes played
    "position",
]


def extract_epl_teams(players_df: Optional[pd.DataFrame]) -> set[str]:
    """Extract canonical Understat EPL team names from players_df['team_title']."""
    if players_df is None or players_df.empty or "team_title" not in players_df.columns:
        return set()
    teams: set[str] = set()
    for val in players_df["team_title"].dropna().astype(str):
        for part in val.split(","):
            name = part.strip()
            if name:
                teams.add(name)
    return teams


class UnderstatClient:
    """
    Async context manager wrapping the two Understat XHR GET data endpoints.

    Parameters
    ----------
    concurrency : int
        Max simultaneous requests for the per-player match fetch loop.
    request_delay : float
        Seconds to sleep between individual requests (per worker).
    timeout : float
        Total per-request timeout in seconds (default 30s).
    max_retries : int
        Max attempts for retryable transient errors (default 3).
    """

    def __init__(
        self,
        concurrency: int = 10,
        request_delay: float = 0.1,
        timeout: float = 30.0,
        max_retries: int = 3,
    ):
        self.concurrency = concurrency
        self.delay = request_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self._session: Optional[aiohttp.ClientSession] = None
        self._epl_teams: set[str] = set()

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    async def __aenter__(self):
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        connector = aiohttp.TCPConnector(ssl=ssl_ctx)
        client_timeout = aiohttp.ClientTimeout(total=self.timeout)
        self._session = aiohttp.ClientSession(
            connector=connector,
            headers=HEADERS,
            timeout=client_timeout,
        )
        return self

    async def __aexit__(self, *args):
        if self._session:
            await self._session.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _get(self, path: str, referer: Optional[str] = None) -> dict:
        """
        GET JSON with retry logic (exponential backoff: 1s, 2s, ...).

        Retries transient aiohttp.ClientError, asyncio.TimeoutError, and
        JSON decoding errors. Does NOT retry permanent 4xx errors such as
        404 or 405.
        """
        url = f"{BASE_URL}/{path.lstrip('/')}"
        req_headers = {"Referer": referer} if referer else None

        for attempt in range(self.max_retries):
            try:
                async with self._session.get(url, headers=req_headers) as resp:
                    if resp.status in NON_RETRYABLE_STATUS_CODES:
                        resp.raise_for_status()
                    resp.raise_for_status()
                    payload = await resp.json(content_type=None)
                    if not isinstance(payload, dict):
                        raise ValueError(f"Unexpected JSON payload type from {path}: {type(payload).__name__}")
                    return payload
            except aiohttp.ClientResponseError as e:
                if e.status in NON_RETRYABLE_STATUS_CODES or attempt == self.max_retries - 1:
                    raise
                wait_time = 2 ** attempt
                logger.warning(
                    f"Request to {path} failed (HTTP {e.status}), retrying in {wait_time}s... "
                    f"(attempt {attempt + 1}/{self.max_retries})"
                )
                await asyncio.sleep(wait_time)
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, json.JSONDecodeError) as e:
                if attempt == self.max_retries - 1:
                    raise
                wait_time = 2 ** attempt
                logger.warning(
                    f"Request to {path} failed ({type(e).__name__}), retrying in {wait_time}s... "
                    f"(attempt {attempt + 1}/{self.max_retries})"
                )
                await asyncio.sleep(wait_time)

        raise RuntimeError(f"Exhausted retries fetching {path}")

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    async def get_league_players(self, season: str) -> pd.DataFrame:
        """
        Return season totals for all EPL players via GET /getLeagueData/EPL/{season}.

        Parameters
        ----------
        season : str
            Season start year (e.g. "2026" for the 2026/27 season).

        Returns
        -------
        pd.DataFrame
            One row per player. Key columns: id, player_name, xG, xA,
            shots, key_passes, team_title, position.
        """
        logger.info(f"Fetching EPL player stats for season {season}...")
        referer = f"{BASE_URL}/league/EPL/{season}"
        data = await self._get(f"getLeagueData/EPL/{season}", referer=referer)
        players = data.get("players", [])
        if not players:
            return pd.DataFrame(columns=PLAYER_COLS)

        df = pd.DataFrame(players)
        cols = [c for c in PLAYER_COLS if c in df.columns]
        df = df[cols].copy()

        # Cast numeric strings to float
        for col in ["xG", "xA", "npxG", "xGChain", "xGBuildup"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Cache EPL team titles so subsequent get_all_player_matches calls can filter cleanly
        self._epl_teams = extract_epl_teams(df)

        logger.info(f"  {len(df)} players returned ({len(self._epl_teams)} EPL teams).")
        return df

    async def get_player_matches(self, understat_id: int | str) -> pd.DataFrame:
        """
        Return match-by-match stats for a single player via GET /getPlayerData/{id}.

        Supports both top-level `"matches"` (current API) and legacy
        `"response": {"matches": ...}` nesting.
        """
        referer = f"{BASE_URL}/player/{understat_id}"
        data = await self._get(f"getPlayerData/{understat_id}", referer=referer)
        matches = data.get("matches") or data.get("response", {}).get("matches", [])

        if not matches:
            return pd.DataFrame()

        df = pd.DataFrame(matches)
        df["understat_id"] = str(understat_id)
        cols = [c for c in MATCH_COLS if c in df.columns]
        df = df[cols].copy()

        # Cast numeric columns
        for col in [
            "goals", "xG", "assists", "xA", "shots", "key_passes",
            "npg", "npxG", "xGChain", "xGBuildup", "time",
        ]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df

    async def get_all_player_matches(
        self,
        understat_ids: list,
        season_filter: str,
        log_every: int = 50,
        epl_teams: Optional[set[str]] = None,
    ) -> pd.DataFrame:
        """
        Fetch match-by-match stats for all players concurrently.

        Parameters
        ----------
        understat_ids : list
            List of Understat player IDs (strings or ints).
        season_filter : str
            Keep only matches from this season year (e.g. "2026").
        log_every : int
            Log progress every N players.
        epl_teams : set[str] | None
            Optional set of EPL team titles used to filter out non-EPL
            league matches (Serie A / Bundesliga / etc.). When omitted,
            falls back to the teams observed during `get_league_players()`.

        Returns
        -------
        pd.DataFrame
            One row per player per EPL match, filtered to season_filter.
        """
        active_teams = epl_teams if epl_teams is not None else (self._epl_teams or None)
        semaphore = asyncio.Semaphore(self.concurrency)
        results = []
        total = len(understat_ids)

        async def fetch_one(pid):
            async with semaphore:
                try:
                    df = await self.get_player_matches(pid)
                    if not df.empty and season_filter:
                        df = df[df["season"].astype(str) == str(season_filter)]
                    if (
                        not df.empty
                        and active_teams
                        and {"h_team", "a_team"}.issubset(df.columns)
                    ):
                        df = df[df["h_team"].isin(active_teams) & df["a_team"].isin(active_teams)]
                    if self.delay > 0:
                        await asyncio.sleep(self.delay)
                    return df
                except Exception as e:
                    logger.warning(f"  Skipped player {pid}: {e}")
                    return pd.DataFrame()

        tasks = [fetch_one(pid) for pid in understat_ids]

        for i, coro in enumerate(asyncio.as_completed(tasks)):
            df = await coro
            if not df.empty:
                results.append(df)
            if log_every and i % log_every == 0:
                logger.info(f"  {i}/{total} players fetched...")

        if not results:
            return pd.DataFrame()

        combined = pd.concat(results, ignore_index=True)
        logger.info(f"Done. {len(combined)} match rows for {total} players.")
        return combined
