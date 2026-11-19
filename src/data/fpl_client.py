"""
FPL API client.

Wraps the three endpoints used by this project:
  - /bootstrap-static/      → players, teams, gameweek metadata
  - /fixtures/              → all fixtures + FDR
  - /element-summary/{id}/  → per-player gameweek history (incl. native Opta xG/xA)

Usage
-----
    from src.data.fpl_client import FPLClient

    client = FPLClient()
    players_df = client.get_players()
    gw_df      = client.get_all_gameweeks(players_df["id"].tolist())
    fixtures_df = client.get_fixtures()
"""

import logging
import time
from typing import Optional

import pandas as pd
import requests
from requests.exceptions import HTTPError, RequestException

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Columns to keep from the bootstrap elements array
PLAYER_COLS = [
    "id", "first_name", "second_name", "web_name",
    "element_type",         # 1=GKP 2=DEF 3=MID 4=FWD
    "team",
    "now_cost",             # price × 10 → divided to £m on load
    "selected_by_percent",
    "total_points",
    "minutes",
    "goals_scored", "assists", "clean_sheets", "bonus",
    "ict_index",
    "form",
    "status",               # a=available d=doubtful i=injured s=suspended u=unavailable
    "chance_of_playing_next_round",
    "news",
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "expected_goals_conceded",
    "starts",
]

PLAYER_NUMERIC_COLS = [
    "selected_by_percent",
    "ict_index",
    "form",
    "chance_of_playing_next_round",
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "expected_goals_conceded",
    "starts",
]

# Columns to keep from element-summary history
GW_COLS = [
    "player_id", "round",
    "total_points",
    "minutes", "goals_scored", "assists", "clean_sheets",
    "goals_conceded", "own_goals", "penalties_saved", "penalties_missed",
    "yellow_cards", "red_cards", "saves", "bonus", "bps",
    "influence", "creativity", "threat", "ict_index",
    "expected_goals", "expected_assists",
    "expected_goal_involvements", "expected_goals_conceded",
    "starts", "defensive_contribution", "transfers_balance",
    "value",        # price at this GW × 10
    "selected",     # ownership count at this GW
    "was_home",
    "opponent_team",
    "kickoff_time",
]

GW_NUMERIC_COLS = [
    "influence", "creativity", "threat", "ict_index",
    "expected_goals", "expected_assists",
    "expected_goal_involvements", "expected_goals_conceded",
    "starts", "defensive_contribution", "transfers_balance",
]

# Columns to keep from fixtures
FIXTURE_COLS = [
    "id", "event",
    "team_h", "team_a",
    "team_h_difficulty", "team_a_difficulty",
    "team_h_score", "team_a_score",
    "finished", "kickoff_time",
]

EVENT_COLS = [
    "id", "name", "deadline_time", "finished", "data_checked",
    "is_current", "is_next",
    "average_entry_score", "highest_score",
]

POSITION_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


class FPLClient:
    BASE_URL = "https://fantasy.premierleague.com/api/"

    def __init__(
        self,
        request_delay: float = 0.05,
        timeout: float = 15.0,
        max_retries: int = 4,
    ):
        """
        Parameters
        ----------
        request_delay : float
            Seconds to sleep between per-player requests (default 50ms).
        timeout : float
            Per-request timeout in seconds.
        max_retries : int
            Max attempts for transient HTTP 429/5xx or network failures.
        """
        self.delay = request_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self._bootstrap_cache: Optional[dict] = None
        self._session = requests.Session()
        self._session.headers.update(DEFAULT_HEADERS)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get(self, endpoint: str) -> dict:
        """
        Fetch from endpoint using a persistent Session with exponential
        backoff on transient 429 / 5xx / timeout / connection errors.
        Non-retryable 4xx responses raise immediately.
        """
        url = f"{self.BASE_URL}{endpoint}"

        for attempt in range(self.max_retries):
            try:
                resp = self._session.get(url, timeout=self.timeout)
                if resp.status_code in RETRYABLE_STATUS_CODES:
                    if attempt == self.max_retries - 1:
                        resp.raise_for_status()
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after is not None:
                        try:
                            wait_time = min(float(retry_after), 30.0)
                        except ValueError:
                            wait_time = float(2 ** attempt)
                    else:
                        wait_time = float(2 ** attempt)
                    logger.warning(
                        f"HTTP {resp.status_code} on {endpoint}, retrying in {wait_time:.1f}s... "
                        f"(attempt {attempt + 1}/{self.max_retries})"
                    )
                    time.sleep(wait_time)
                    continue
                resp.raise_for_status()
                return resp.json()
            except HTTPError as e:
                status = e.response.status_code if e.response is not None else None
                if status is not None and 400 <= status < 500 and status != 429:
                    raise
                if attempt == self.max_retries - 1:
                    raise
                wait_time = float(2 ** attempt)
                logger.warning(
                    f"HTTP error ({status}) on {endpoint}, retrying in {wait_time:.1f}s... "
                    f"(attempt {attempt + 1}/{self.max_retries})"
                )
                time.sleep(wait_time)
            except (RequestException, ValueError) as e:
                if attempt == self.max_retries - 1:
                    raise
                wait_time = float(2 ** attempt)
                logger.warning(
                    f"Request failed ({type(e).__name__}) on {endpoint}, "
                    f"retrying in {wait_time:.1f}s... (attempt {attempt + 1}/{self.max_retries})"
                )
                time.sleep(wait_time)

        raise RuntimeError(f"Exhausted retries fetching {endpoint}")

    def _bootstrap(self) -> dict:
        """Fetch and cache bootstrap-static so we only hit it once."""
        if self._bootstrap_cache is None:
            logger.info("Fetching bootstrap-static...")
            self._bootstrap_cache = self._get("bootstrap-static/")
        return self._bootstrap_cache

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def get_players(self) -> pd.DataFrame:
        """
        Return one row per player with current-season snapshot columns.
        Price is converted from tenths to £m (e.g. 65 → 6.5).
        A human-readable 'position' column is added.
        """
        elements = self._bootstrap()["elements"]
        raw_df = pd.DataFrame(elements)
        cols = [c for c in PLAYER_COLS if c in raw_df.columns]
        df = raw_df[cols].copy()
        if "now_cost" in df.columns:
            df["now_cost"] = pd.to_numeric(df["now_cost"], errors="coerce") / 10
        if "element_type" in df.columns:
            df["position"] = df["element_type"].map(POSITION_MAP)
        for col in PLAYER_NUMERIC_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def get_teams(self) -> pd.DataFrame:
        """Return team ID → name mapping."""
        teams = self._bootstrap()["teams"]
        return pd.DataFrame(teams)[["id", "name", "short_name"]]

    def get_events(self) -> pd.DataFrame:
        """Return gameweek metadata (deadlines, scores, finished/data_checked flags)."""
        events = self._bootstrap()["events"]
        df = pd.DataFrame(events)
        cols = [c for c in EVENT_COLS if c in df.columns]
        return df[cols].copy()

    def get_current_gameweek(self) -> Optional[int]:
        """Return the current gameweek number, or None if between seasons."""
        events = self.get_events()
        if events.empty or "is_current" not in events.columns:
            return None
        current = events.loc[events["is_current"].fillna(False).astype(bool), "id"]
        return int(current.iloc[0]) if not current.empty else None

    def get_latest_finished_gw(self, events: Optional[pd.DataFrame] = None) -> Optional[int]:
        """
        Return the highest gameweek ID that is finished and data-checked.

        Falls back to `finished == True` if `data_checked` is absent or all
        null (e.g., in mocked test fixtures or older payloads).
        """
        if events is None:
            events = self.get_events()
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

    def get_fixtures(self) -> pd.DataFrame:
        """
        Return all fixtures for the season with FDR ratings.
        """
        raw = self._get("fixtures/")
        df = pd.DataFrame(raw)
        cols = [c for c in FIXTURE_COLS if c in df.columns]
        return df[cols].copy()

    def get_player_history(self, player_id: int) -> pd.DataFrame:
        """
        Return gameweek-by-gameweek history for a single player, including
        FPL native Opta xG/xA/starts/defensive_contribution fields when present.
        Returns an empty DataFrame if the player has no history yet.
        """
        raw = self._get(f"element-summary/{player_id}/")
        history = raw.get("history", [])
        if not history:
            return pd.DataFrame()

        df = pd.DataFrame(history)
        df["player_id"] = player_id
        cols = [c for c in GW_COLS if c in df.columns]
        df = df[cols].copy()

        if "value" in df.columns:
            df["value"] = pd.to_numeric(df["value"], errors="coerce") / 10

        for col in GW_NUMERIC_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    # Alias for callers referencing per-player gameweeks by either name
    get_player_gameweeks = get_player_history

    def get_all_gameweeks(
        self,
        player_ids: list[int],
        log_every: int = 50,
        max_failure_rate: float = 0.15,
    ) -> pd.DataFrame:
        """
        Fetch gameweek history for every player in player_ids.

        Catches transient RequestException per player, logs total failure
        count, and raises RuntimeError if more than `max_failure_rate`
        (default 15%) of players fail so partial/corrupted fetches never
        overwrite local parquets or advance pipeline state.
        """
        records = []
        failed_count = 0
        total = len(player_ids)

        for i, pid in enumerate(player_ids):
            try:
                df = self.get_player_history(pid)
                if not df.empty:
                    records.append(df)
            except RequestException as e:
                failed_count += 1
                logger.warning(f"Skipped player {pid}: {type(e).__name__}: {e}")

            if log_every and i % log_every == 0:
                logger.info(f"  {i}/{total} players fetched...")

            if self.delay > 0:
                time.sleep(self.delay)

        if failed_count > 0:
            failure_rate = failed_count / total if total else 0.0
            logger.warning(
                f"FPL gameweek fetch had {failed_count}/{total} player failures "
                f"({failure_rate:.1%})."
            )
            if total > 0 and failure_rate > max_failure_rate:
                raise RuntimeError(
                    f"Aborted FPL gameweek fetch: {failed_count}/{total} players failed "
                    f"({failure_rate:.1%} > {max_failure_rate:.0%} threshold)."
                )

        if not records:
            return pd.DataFrame()

        result = pd.concat(records, ignore_index=True)
        logger.info(
            f"Done. {len(result)} gameweek rows for {total - failed_count}/{total} players."
        )
        return result
