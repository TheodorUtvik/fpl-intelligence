"""
Feature engineering pipeline.

Transforms the merged FPL + Understat dataset into a modelling-ready
feature matrix.

Temporal alignment (zero future leakage, zero blind gap)
--------------------------------------------------------
Each row `(player_id, round == N)` represents everything known immediately
*after* gameweek N finishes, paired with target `pts_next_gw` (gameweek N+1
points). Therefore:
  - Rolling form, minutes, xG/xA, shots/key passes, BPS/saves/starts/defcon
    at `round == N` include rounds `<= N` (no redundant `.shift(1)`).
  - Opponent defensive strength (`opp_goals_conceded_avg`) uses only
    `finished` fixtures with `event <= N`, joined onto the `N+1` opponent.
  - `(player_id, round)` is reindexed onto a contiguous round grid up to
    `latest_gw` before rolling / target computation so Blank GWs never cause
    `shift(-1)` to skip ahead or drop players whose team blanked in `latest_gw`.

Usage
-----
    from src.features.engineer import FeatureEngineer

    eng = FeatureEngineer()
    features_df = eng.fit_transform(merged_df, fixtures_df)
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

META_COLS = [
    "player_id", "web_name", "round", "position", "team",
    "total_points", "minutes",
]

MODEL_FEATURE_COLS = [
    "rolling_pts_3gw", "rolling_pts_5gw",
    "rolling_minutes_3gw", "rolling_minutes_5gw",
    "minutes_consistency", "blank_gw_flag", "form_streak",
    "rolling_xg_3gw", "rolling_xg_5gw",
    "rolling_xa_3gw", "rolling_xa_5gw",
    "xg_overperformance", "shots_per_90", "key_passes_per_90",
    "rolling_bps_3gw", "rolling_saves_3gw",
    "rolling_starts_3gw", "rolling_defcon_3gw",
    "chance_of_playing_next_round",
    "fdr_next", "fdr_next3", "is_home_next",
    "opp_goals_conceded_avg", "has_fixture", "n_fixtures_next",
    "value", "price_change_3gw", "pts_per_million",
    "ownership_pct", "ownership_change_3gw", "is_differential",
    "gw_number", "games_played",
    "is_gkp", "is_def", "is_mid", "is_fwd",
]

TARGET_COL = "pts_next_gw"

FEATURE_COLS = META_COLS + MODEL_FEATURE_COLS + [TARGET_COL]

_COUNT_SUM_COLS = [
    "total_points", "minutes", "goals_scored", "assists", "clean_sheets",
    "goals_conceded", "own_goals", "penalties_saved", "penalties_missed",
    "yellow_cards", "red_cards", "saves", "bonus", "bps",
    "influence", "creativity", "threat", "ict_index",
    "expected_goals", "expected_assists",
    "expected_goal_involvements", "expected_goals_conceded",
    "starts", "defensive_contribution", "transfers_balance",
    "xG", "xA", "shots", "key_passes", "npxG", "xGChain", "xGBuildup", "us_minutes",
]


class FeatureEngineer:

    def fit_transform(
        self,
        merged_df: pd.DataFrame,
        fixtures_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Build the full feature set from the merged dataset.

        Parameters
        ----------
        merged_df : pd.DataFrame
            Output of the merge step (merged_players.parquet).
        fixtures_df : pd.DataFrame
            Raw fixtures from fpl_fixtures.parquet.

        Returns
        -------
        pd.DataFrame
            One row per player per gameweek with all engineered features,
            actual `total_points`/`minutes`, and target `pts_next_gw`.
        """
        if merged_df is None or merged_df.empty:
            return pd.DataFrame(columns=FEATURE_COLS)

        df = merged_df.copy()
        df = self._fix_dtypes(df)
        df = self._aggregate_player_round(df)
        df = self._reindex_player_rounds(df)
        df = self._rolling_form(df)
        df = self._rolling_xg(df)
        df = self._fixture_features(df, fixtures_df)
        df = self._value_features(df)
        df = self._encode_position(df)
        df = self._target(df)
        df = self._select_and_filter(df)
        logger.info(f"Feature engineering complete: {df.shape}")
        return df

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------

    def _fix_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = [
            "total_points", "minutes", "goals_scored", "assists",
            "bps", "saves", "starts", "defensive_contribution", "transfers_balance",
            "influence", "creativity", "threat", "ict_index",
            "expected_goals", "expected_assists",
            "expected_goal_involvements", "expected_goals_conceded",
            "xG", "xA", "shots", "key_passes", "npxG", "xGChain", "xGBuildup", "us_minutes",
            "value", "selected", "now_cost",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if "kickoff_time" in df.columns:
            df["kickoff_time"] = pd.to_datetime(df["kickoff_time"], utc=True, errors="coerce")

        # Prefer FPL native Opta xG/xA when present and non-null, falling back to Understat
        us_xg = df["xG"] if "xG" in df.columns else pd.Series(np.nan, index=df.index, dtype=float)
        us_xa = df["xA"] if "xA" in df.columns else pd.Series(np.nan, index=df.index, dtype=float)
        if "expected_goals" in df.columns:
            df["xG"] = df["expected_goals"].combine_first(us_xg).fillna(0.0)
        else:
            df["xG"] = us_xg.fillna(0.0)
        if "expected_assists" in df.columns:
            df["xA"] = df["expected_assists"].combine_first(us_xa).fillna(0.0)
        else:
            df["xA"] = us_xa.fillna(0.0)

        # Ensure optional stat columns exist cleanly with 0.0 defaults
        for col in [
            "goals_scored", "shots", "key_passes", "npxG", "xGChain", "xGBuildup", "us_minutes",
            "bps", "saves", "starts", "defensive_contribution", "value", "selected",
        ]:
            if col not in df.columns:
                df[col] = 0.0
            else:
                df[col] = df[col].fillna(0.0)

        if "chance_of_playing_next_round" in df.columns:
            df["chance_of_playing_next_round"] = (
                pd.to_numeric(df["chance_of_playing_next_round"], errors="coerce").fillna(100.0)
            )
        else:
            df["chance_of_playing_next_round"] = 100.0

        df["round"] = pd.to_numeric(df["round"], errors="coerce").astype(int)
        df = df.sort_values(["player_id", "round"]).reset_index(drop=True)
        return df

    def _aggregate_player_round(self, df: pd.DataFrame) -> pd.DataFrame:
        before = len(df)
        sort_cols = ["player_id", "round", "kickoff_time"] if "kickoff_time" in df.columns else ["player_id", "round"]
        df = df.sort_values(sort_cols).reset_index(drop=True)

        last_cols = ["value", "selected", "now_cost", "kickoff_time", "chance_of_playing_next_round"]
        first_cols = ["web_name", "position", "team"]

        agg = {}
        for col in _COUNT_SUM_COLS:
            if col in df.columns:
                agg[col] = "sum"
        for col in last_cols:
            if col in df.columns:
                agg[col] = "last"
        for col in first_cols:
            if col in df.columns:
                agg[col] = "first"

        out = df.groupby(["player_id", "round"], as_index=False).agg(agg)
        if len(out) < before:
            logger.info(f"Collapsed merged rows from {before} to {len(out)} on (player_id, round)")
        return out

    def _reindex_player_rounds(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Reindex each active player over a contiguous round grid
        `[first_round(player) .. max_round]` so Blank GWs appear explicitly
        with 0 points / 0 minutes instead of creating round gaps.

        Prevents:
          1. `shift(-1)` jumping across a Blank GW onto GW N+2's points.
          2. Players whose team blanked in `latest_gw` disappearing from
             inference for `latest_gw + 1`.
        """
        max_round = int(df["round"].max())
        first_rounds = df.groupby("player_id")["round"].min()

        grid_pids: list = []
        grid_rounds: list[int] = []
        for pid, first_r in first_rounds.items():
            r_start = int(first_r)
            if r_start <= max_round:
                n = max_round - r_start + 1
                grid_pids.extend([pid] * n)
                grid_rounds.extend(range(r_start, max_round + 1))

        grid = pd.DataFrame({"player_id": grid_pids, "round": grid_rounds})
        out = grid.merge(df, on=["player_id", "round"], how="left")
        out = out.sort_values(["player_id", "round"]).reset_index(drop=True)

        # Counting stats are 0 on blank rounds
        for col in _COUNT_SUM_COLS:
            if col in out.columns:
                out[col] = out[col].fillna(0.0)

        # Identity & snapshot state carry forward from the player's prior round
        carry_cols = ["web_name", "position", "team", "value", "selected", "now_cost", "chance_of_playing_next_round"]
        present_carry = [c for c in carry_cols if c in out.columns]
        if present_carry:
            out[present_carry] = out.groupby("player_id")[present_carry].ffill()

        if "chance_of_playing_next_round" in out.columns:
            out["chance_of_playing_next_round"] = out["chance_of_playing_next_round"].fillna(100.0)
        for col in ["value", "selected"]:
            if col in out.columns:
                out[col] = out[col].fillna(0.0)

        return out

    def _rolling_form(self, df: pd.DataFrame) -> pd.DataFrame:
        grp = df.groupby("player_id")

        for col, prefix, windows in [
            ("total_points", "rolling_pts", [3, 5]),
            ("minutes", "rolling_minutes", [3, 5]),
            ("bps", "rolling_bps", [3]),
            ("saves", "rolling_saves", [3]),
            ("starts", "rolling_starts", [3]),
            ("defensive_contribution", "rolling_defcon", [3]),
        ]:
            for w in windows:
                df[f"{prefix}_{w}gw"] = grp[col].transform(
                    lambda s, ww=w: s.rolling(ww, min_periods=1).mean()
                )

        df["minutes_consistency"] = grp["minutes"].transform(
            lambda s: s.rolling(5, min_periods=2).std()
        ).fillna(0.0)

        df["blank_gw_flag"] = (df["minutes"] == 0).astype(int)

        def _streak(pts: pd.Series) -> pd.Series:
            streak = []
            count = 0
            for p in pts:
                if pd.notna(p) and p > 4:
                    count += 1
                else:
                    count = 0
                streak.append(count)
            return pd.Series(streak, index=pts.index)

        df["form_streak"] = grp["total_points"].transform(_streak)
        return df

    def _rolling_xg(self, df: pd.DataFrame) -> pd.DataFrame:
        grp = df.groupby("player_id")

        for stat, windows in [("xG", [3, 5]), ("xA", [3, 5])]:
            for w in windows:
                df[f"rolling_{stat.lower()}_{w}gw"] = grp[stat].transform(
                    lambda s, ww=w: s.rolling(ww, min_periods=1).mean()
                )

        df["goals_minus_xg"] = df["goals_scored"] - df["xG"]
        df["xg_overperformance"] = df.groupby("player_id")["goals_minus_xg"].transform(
            lambda s: s.rolling(5, min_periods=1).mean()
        ).fillna(0.0)
        df.drop(columns=["goals_minus_xg"], inplace=True)

        # Per-90 rates guarded by >= 30 rolling minutes and capped at 25.0 to prevent explosions
        rolling_shots_sum = grp["shots"].transform(lambda s: s.rolling(5, min_periods=1).sum())
        rolling_kp_sum = grp["key_passes"].transform(lambda s: s.rolling(5, min_periods=1).sum())
        rolling_min_sum = grp["minutes"].transform(lambda s: s.rolling(5, min_periods=1).sum())

        valid_min = rolling_min_sum >= 30.0
        safe_min = np.where(valid_min, rolling_min_sum, 90.0)
        df["shots_per_90"] = np.where(
            valid_min,
            np.clip(rolling_shots_sum / (safe_min / 90.0), 0.0, 25.0),
            0.0,
        )
        df["key_passes_per_90"] = np.where(
            valid_min,
            np.clip(rolling_kp_sum / (safe_min / 90.0), 0.0, 25.0),
            0.0,
        )
        return df

    def _fixture_features(self, df: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
        if fixtures is None or fixtures.empty:
            df["fdr_next"] = 3.0
            df["fdr_next3"] = 3.0
            df["is_home_next"] = 0.0
            df["opp_goals_conceded_avg"] = 1.3
            df["has_fixture"] = 0
            df["n_fixtures_next"] = 0
            return df

        valid_fixtures = fixtures.dropna(subset=["event"]).copy()
        valid_fixtures["event"] = pd.to_numeric(valid_fixtures["event"], errors="coerce")
        valid_fixtures = valid_fixtures.dropna(subset=["event"]).copy()
        valid_fixtures["event"] = valid_fixtures["event"].astype(int)

        if valid_fixtures.empty:
            df["fdr_next"] = 3.0
            df["fdr_next3"] = 3.0
            df["is_home_next"] = 0.0
            df["opp_goals_conceded_avg"] = 1.3
            df["has_fixture"] = 0
            df["n_fixtures_next"] = 0
            return df

        # Build home and away perspectives
        home = valid_fixtures[["event", "team_h", "team_a", "team_h_difficulty"]].rename(
            columns={"event": "round", "team_h": "team_id", "team_a": "opponent_id", "team_h_difficulty": "fdr"}
        ).assign(is_home=1)

        away = valid_fixtures[["event", "team_a", "team_h", "team_a_difficulty"]].rename(
            columns={"event": "round", "team_a": "team_id", "team_h": "opponent_id", "team_a_difficulty": "fdr"}
        ).assign(is_home=0)

        fixture_lookup = pd.concat([home, away], ignore_index=True)

        # Opponent rolling goals conceded as of end of `round` (strictly finished fixtures with event <= round).
        # Deduplicated to 1 row per (round, team_id) and forward-filled across Blank GWs so
        # inference rows at `round == latest_gw` join real opponent defensive strength (std > 0).
        finished_mask = (
            valid_fixtures["finished"].fillna(False).astype(bool)
            if "finished" in valid_fixtures.columns
            else pd.Series(False, index=valid_fixtures.index)
        )
        finished = valid_fixtures[finished_mask].copy()

        max_round = int(max(df["round"].max(), valid_fixtures["event"].max()))
        all_teams = sorted(
            set(fixture_lookup["team_id"].dropna().astype(int).unique())
            | set(df["team"].dropna().astype(int).unique())
        )

        if not finished.empty and {"team_h_score", "team_a_score"}.issubset(finished.columns):
            sort_extra = ["kickoff_time"] if "kickoff_time" in finished.columns else []
            hc = finished[["event", "team_h", "team_a_score", *sort_extra]].rename(
                columns={"event": "round", "team_h": "team_id", "team_a_score": "gc"}
            )
            ac = finished[["event", "team_a", "team_h_score", *sort_extra]].rename(
                columns={"event": "round", "team_a": "team_id", "team_h_score": "gc"}
            )
            tc = pd.concat([hc, ac], ignore_index=True).sort_values(["team_id", "round", *sort_extra])
            tc["gc"] = pd.to_numeric(tc["gc"], errors="coerce").fillna(0.0)
            tc["opp_goals_conceded_avg"] = tc.groupby("team_id")["gc"].transform(
                lambda s: s.rolling(5, min_periods=1).mean()
            )
            # Collapse DGW rounds to a single post-round rolling value per (team_id, round)
            tc_round = (
                tc.groupby(["team_id", "round"], as_index=False)["opp_goals_conceded_avg"]
                .last()
            )
            # Reindex every team over rounds 1..max_round and forward-fill across Blank GWs
            team_grid = pd.MultiIndex.from_product(
                [all_teams, range(1, max_round + 1)],
                names=["team_id", "round"],
            ).to_frame(index=False)
            opp_lookup = team_grid.merge(tc_round, on=["team_id", "round"], how="left")
            opp_lookup = opp_lookup.sort_values(["team_id", "round"]).reset_index(drop=True)
            opp_lookup["opp_goals_conceded_avg"] = (
                opp_lookup.groupby("team_id")["opp_goals_conceded_avg"].ffill()
            )
        else:
            opp_lookup = pd.DataFrame(columns=["round", "team_id", "opp_goals_conceded_avg"])

        # Join opponent defensive record as of `round = next_round - 1` onto each next-GW fixture
        df["next_round"] = df["round"] + 1
        next_fix = fixture_lookup.rename(columns={"round": "next_round"}).copy()
        next_fix["round"] = next_fix["next_round"] - 1
        next_fix = next_fix.merge(
            opp_lookup.rename(columns={"team_id": "opponent_id"}),
            on=["round", "opponent_id"],
            how="left",
        )
        next_team = (
            next_fix
            .groupby(["next_round", "team_id"], as_index=False)
            .agg(
                fdr_next=("fdr", "mean"),
                is_home_next=("is_home", "mean"),
                opp_goals_conceded_avg=("opp_goals_conceded_avg", "mean"),
                n_fixtures_next=("fdr", "size"),
            )
        )
        next_team["has_fixture"] = (next_team["n_fixtures_next"] > 0).astype(int)

        df = df.merge(
            next_team[[
                "next_round", "team_id", "fdr_next", "is_home_next",
                "opp_goals_conceded_avg", "has_fixture", "n_fixtures_next",
            ]],
            left_on=["next_round", "team"],
            right_on=["next_round", "team_id"],
            how="left",
        ).drop(columns=["team_id", "next_round"])

        df["has_fixture"] = df["has_fixture"].fillna(0).astype(int)
        df["n_fixtures_next"] = df["n_fixtures_next"].fillna(0).astype(int)
        df["fdr_next"] = df["fdr_next"].fillna(3.0)
        df["is_home_next"] = df["is_home_next"].fillna(0.0)

        median_opp_gc = df["opp_goals_conceded_avg"].median()
        if pd.isna(median_opp_gc):
            median_opp_gc = 1.3
        df["opp_goals_conceded_avg"] = df["opp_goals_conceded_avg"].fillna(median_opp_gc)

        # FDR next 3 fixtures — vectorised via reverse-offset expand
        fdr3_parts = []
        for offset in [1, 2, 3]:
            tmp = fixture_lookup[["round", "team_id", "fdr"]].copy()
            tmp["round"] = tmp["round"] - offset
            fdr3_parts.append(tmp)
        fdr3_lookup = (
            pd.concat(fdr3_parts, ignore_index=True)
            .groupby(["round", "team_id"], as_index=False)["fdr"]
            .mean()
            .rename(columns={"team_id": "team", "fdr": "fdr_next3"})
        )
        df = df.merge(fdr3_lookup, on=["round", "team"], how="left")
        df["fdr_next3"] = df["fdr_next3"].fillna(3.0)
        return df

    def _value_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["price_change_3gw"] = (df["value"] - df.groupby("player_id")["value"].shift(3)).fillna(0.0)
        df["pts_per_million"] = (df["rolling_pts_5gw"] / df["value"].replace(0, np.nan)).fillna(0.0)

        # Dynamic ownership % relative to estimated total active managers per round (sum(selected) / 15)
        round_total_selected = df.groupby("round")["selected"].transform("sum")
        round_max_selected = df.groupby("round")["selected"].transform("max")
        est_managers = np.maximum(round_total_selected / 15.0, round_max_selected)
        safe_managers = np.where(est_managers > 0, est_managers, 1.0)
        df["ownership_pct"] = np.round(
            np.where(
                est_managers > 0,
                np.clip((df["selected"] / safe_managers) * 100.0, 0.0, 100.0),
                0.0,
            ),
            2,
        )

        df["ownership_change_3gw"] = (
            df["ownership_pct"] - df.groupby("player_id")["ownership_pct"].shift(3)
        ).fillna(0.0)
        df["is_differential"] = (df["ownership_pct"] < 10.0).astype(int)
        df["gw_number"] = df["round"]
        df["games_played"] = (df["minutes"] > 0).groupby(df["player_id"]).cumsum().astype(int)
        return df

    def _encode_position(self, df: pd.DataFrame) -> pd.DataFrame:
        for pos in ["GKP", "DEF", "MID", "FWD"]:
            df[f"is_{pos.lower()}"] = (df["position"] == pos).astype(int)
        return df

    def _target(self, df: pd.DataFrame) -> pd.DataFrame:
        df[TARGET_COL] = df.groupby("player_id")["total_points"].shift(-1)
        return df

    def _select_and_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in FEATURE_COLS if c in df.columns]
        out = df[cols].copy()
        # Keep rows whose pts_next_gw is null (inference rows at latest round);
        # drop only rows missing core engineered inputs.
        out = out.dropna(subset=["rolling_pts_3gw"]).reset_index(drop=True)
        return out
