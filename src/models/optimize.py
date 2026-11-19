"""
FPL squad optimizer and transfer advisor.

Uses Integer Linear Programming (PuLP) to select the optimal 15-man
FPL squad and recommend transfers given a manager's current squad.

Usage
-----
    from src.models.optimize import FPLOptimizer

    optimizer = FPLOptimizer()

    # Select optimal squad from scratch
    result = optimizer.select_squad(players_df, budget=100.0)

    # Recommend transfers given current squad
    transfers = optimizer.recommend_transfers(
        current_squad_ids=[...],
        players_df=players_df,
        free_transfers=1,
        bank=0.5,
    )
"""

from __future__ import annotations

import logging
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd
from pulp import COIN_CMD, PULP_CBC_CMD, LpBinary, LpMaximize, LpProblem, LpVariable, lpSum, value

logger = logging.getLogger(__name__)

POSITION_COUNTS = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI_POSITION_BOUNDS = {"GKP": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
SQUAD_SIZE = 15
STARTING_XI = 11
MAX_PER_CLUB = 3
VALID_CHIP_MODES = ("standard", "bench_boost", "free_hit")
_TIEBREAK_TOL = 1e-4


def _add_binary_var(prob: LpProblem, name: str):
    """Create a binary decision variable compatible with PuLP 3.x and 4.0."""
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name, cat=LpBinary)
    return LpVariable(name, cat=LpBinary)


def _get_cbc_solver():
    """Return a quiet CBC solver without triggering PuLP 4.0 deprecation warnings."""
    solver = COIN_CMD(msg=0)
    if solver.available():
        return solver
    cbc_path = getattr(PULP_CBC_CMD, "pulp_cbc_path", None)
    if cbc_path:
        bundled = COIN_CMD(path=cbc_path, msg=0)
        if bundled.available():
            return bundled
    return PULP_CBC_CMD(msg=0)


class FPLOptimizer:
    """
    Selects the optimal FPL squad and recommends transfers using ILP.

    Parameters
    ----------
    budget : float
        Total squad budget in £m (default 100.0).
    """

    def __init__(self, budget: float = 100.0):
        self.budget = float(budget)

    def _prepare_player_pool(self, players_df: pd.DataFrame) -> pd.DataFrame:
        """
        Return one row per player_id.

        If a player appears multiple times, keep the latest state row for that
        player (highest games_played when available), so each real player can
        only be selected once.
        """
        df = players_df.copy()
        required = ["player_id", "web_name", "position", "team", "now_cost", "predicted_pts"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"players_df missing required columns: {missing}")

        df = df.dropna(subset=["player_id", "position", "team", "now_cost", "predicted_pts"])
        df["player_id"] = df["player_id"].astype(int)
        if "games_played" in df.columns:
            df = df.sort_values(["player_id", "games_played", "predicted_pts"])
        else:
            df = df.sort_values(["player_id", "predicted_pts"])
        return df.drop_duplicates(subset=["player_id"], keep="last").reset_index(drop=True)

    def _validate_lock_exclude(
        self,
        df: pd.DataFrame,
        budget: float,
        locked_ids: list[int] | None,
        excluded_ids: list[int] | None,
        *,
        is_xi: bool,
    ) -> tuple[set[int], set[int]]:
        """Validate locked/excluded player constraints before invoking ILP."""
        if not np.isfinite(budget) or budget <= 0:
            raise ValueError("Budget must be a positive finite amount.")
        locked = {int(pid) for pid in (locked_ids or [])}
        excluded = {int(pid) for pid in (excluded_ids or [])}
        overlap = locked & excluded
        if overlap:
            raise ValueError("A player cannot be both locked and excluded.")
        if not locked:
            return locked, excluded

        pool_ids = set(df["player_id"].tolist())
        missing = locked - pool_ids
        if missing:
            raise ValueError("One or more locked players are unavailable in the current player pool.")

        max_size = STARTING_XI if is_xi else SQUAD_SIZE
        if len(locked) > max_size:
            raise ValueError(f"Cannot lock more than {max_size} players.")

        locked_df = df[df["player_id"].isin(locked)]
        locked_cost = float(locked_df["now_cost"].sum())
        if locked_cost > float(budget) + 1e-6:
            raise ValueError(
                f"Locked players cost £{locked_cost:.1f}m, exceeding the £{float(budget):.1f}m budget."
            )

        club_counts = locked_df["team"].value_counts()
        if not club_counts.empty and int(club_counts.max()) > MAX_PER_CLUB:
            raise ValueError(
                f"Locked players exceed the maximum of {MAX_PER_CLUB} players from one club."
            )

        pos_counts = locked_df["position"].value_counts().to_dict()
        if is_xi:
            for pos, (_, upper) in XI_POSITION_BOUNDS.items():
                if pos_counts.get(pos, 0) > upper:
                    raise ValueError(f"Locked players exceed the starting XI {pos} limit of {upper}.")
            remaining_needed = sum(
                max(0, lower - pos_counts.get(pos, 0))
                for pos, (lower, _) in XI_POSITION_BOUNDS.items()
            )
            if remaining_needed > STARTING_XI - len(locked):
                raise ValueError("Locked players leave too few slots for a legal starting XI formation.")
        else:
            for pos, quota in POSITION_COUNTS.items():
                if pos_counts.get(pos, 0) > quota:
                    raise ValueError(f"Locked players exceed the squad {pos} limit of {quota}.")

        return locked, excluded

    # ------------------------------------------------------------------
    # Squad selection
    # ------------------------------------------------------------------

    def select_squad(
        self,
        players_df: pd.DataFrame,
        budget: Optional[float] = None,
        *,
        chip_mode: str = "standard",
        locked_ids: list[int] | None = None,
        excluded_ids: list[int] | None = None,
    ) -> dict:
        """
        Select the optimal 15-man squad using ILP.

        Parameters
        ----------
        players_df : pd.DataFrame
            Must contain: player_id, web_name, position, team,
            now_cost (£m), predicted_pts.
        budget : float, optional
            Override the instance budget.
        chip_mode : str, default 'standard'
            One of 'standard' (XI + 2x captain), 'bench_boost' (all 15 + 2x captain),
            or 'free_hit' (XI + 2x captain).
        locked_ids : list[int], optional
            Player IDs forced into the 15-man squad.
        excluded_ids : list[int], optional
            Player IDs excluded from selection.

        Returns
        -------
        dict with keys:
            squad           : pd.DataFrame - selected 15 players
            captain         : str          - captain's web_name
            vice_captain    : str          - vice-captain's web_name
            predicted_total : float        - total predicted pts (native float)
            total_cost      : float        - total squad cost (native float)
            chip_mode       : str          - chip mode used
            status          : str          - 'Optimal' or 'Infeasible'
        """
        if chip_mode not in VALID_CHIP_MODES:
            raise ValueError(f"Unsupported chip_mode '{chip_mode}'. Choose from {', '.join(VALID_CHIP_MODES)}.")

        budget_val = float(self.budget if budget is None else budget)
        df = self._prepare_player_pool(players_df).reset_index(drop=True)
        locked, excluded = self._validate_lock_exclude(
            df, budget_val, locked_ids, excluded_ids, is_xi=False
        )
        players = df.index.tolist()

        prob = LpProblem("FPL_Squad_Selection", LpMaximize)

        # Decision variables
        x = {p: _add_binary_var(prob, f"x_{p}") for p in players}  # in squad
        s = {p: _add_binary_var(prob, f"s_{p}") for p in players}  # starts
        c = {p: _add_binary_var(prob, f"c_{p}") for p in players}  # is captain

        # Objective: Bench Boost scores all 15 + captain; standard/free_hit score XI + captain.
        if chip_mode == "bench_boost":
            points_objective = lpSum(
                float(df.loc[p, "predicted_pts"]) * x[p] + float(df.loc[p, "predicted_pts"]) * c[p]
                for p in players
            )
        else:
            points_objective = lpSum(
                float(df.loc[p, "predicted_pts"]) * s[p] + float(df.loc[p, "predicted_pts"]) * c[p]
                for p in players
            )
        prob += points_objective

        # Budget
        prob += lpSum(float(df.loc[p, "now_cost"]) * x[p] for p in players) <= budget_val

        # Position counts
        for pos, count in POSITION_COUNTS.items():
            pos_players = df[df["position"] == pos].index.tolist()
            prob += lpSum(x[p] for p in pos_players) == count
        prob += lpSum(s[p] for p in players) == STARTING_XI
        for pos, (lower, upper) in XI_POSITION_BOUNDS.items():
            starters_pos = lpSum(s[p] for p in players if df.loc[p, "position"] == pos)
            prob += starters_pos >= lower
            prob += starters_pos <= upper

        # Max 3 per club
        for team_id in df["team"].unique():
            team_players = df[df["team"] == team_id].index.tolist()
            prob += lpSum(x[p] for p in team_players) <= MAX_PER_CLUB

        # Locked & excluded players
        for p in players:
            pid = int(df.loc[p, "player_id"])
            if pid in locked:
                prob += x[p] == 1
            elif pid in excluded:
                prob += x[p] == 0

        # Exactly one captain, must start and be in squad
        prob += lpSum(c[p] for p in players) == 1
        for p in players:
            prob += c[p] <= s[p]
            prob += s[p] <= x[p]

        solver = _get_cbc_solver()
        prob.solve(solver)
        if prob.status != 1:
            logger.error("LP solver returned non-optimal status.")
            return {"status": "Infeasible", "squad": pd.DataFrame(), "chip_mode": chip_mode}

        # Preserve pass-1 solution in case cost tie-breaking ever hits numerical edge cases.
        selected = [p for p in players if (value(x[p]) or 0.0) > 0.5]
        starters_set = {p for p in selected if (value(s[p]) or 0.0) > 0.5}
        captain_idx = next(p for p in players if (value(c[p]) or 0.0) > 0.5)

        # Break equal-scoring squads by total cost without giving bench points
        # a hidden weight or sacrificing optimal points for cheaper players.
        best_points = float(value(points_objective))
        prob += points_objective >= best_points - _TIEBREAK_TOL
        prob.setObjective(-lpSum(float(df.loc[p, "now_cost"]) * x[p] for p in players))
        prob.solve(solver)
        if prob.status == 1:
            selected = [p for p in players if (value(x[p]) or 0.0) > 0.5]
            starters_set = {p for p in selected if (value(s[p]) or 0.0) > 0.5}
            captain_idx = next(p for p in players if (value(c[p]) or 0.0) > 0.5)

        squad_df = df.loc[selected].copy()
        squad_df["is_captain"] = squad_df.index == captain_idx
        squad_df["is_starter"] = [p in starters_set for p in selected]

        # Vice captain: highest predicted pts among non-captain starters
        non_cap = squad_df[squad_df["is_starter"] & ~squad_df["is_captain"]].sort_values(
            "predicted_pts", ascending=False
        )
        vc_name = str(non_cap.iloc[0]["web_name"])
        squad_df["is_vice_captain"] = squad_df.index == non_cap.index[0]
        squad_df["bench_order"] = None
        bench = squad_df[~squad_df["is_starter"]].sort_values("predicted_pts", ascending=False)
        # Public picks positions 12-15: substitute goalkeeper (1), then outfield
        # players in substitution priority order (2-4).
        for order, idx in enumerate(bench[bench["position"] != "GKP"].index, 2):
            squad_df.loc[idx, "bench_order"] = order
        squad_df.loc[~squad_df["is_starter"] & (squad_df["position"] == "GKP"), "bench_order"] = 1

        # Sort by position then predicted pts
        pos_order = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}
        squad_df["pos_order"] = squad_df["position"].map(pos_order)
        squad_df = squad_df.sort_values(["pos_order", "predicted_pts"], ascending=[True, False])
        squad_df = squad_df.drop(columns=["pos_order"])

        if chip_mode == "bench_boost":
            total_pts = sum(
                float(df.loc[p, "predicted_pts"]) * (2 if p == captain_idx else 1)
                for p in selected
            )
        else:
            total_pts = sum(
                float(df.loc[p, "predicted_pts"]) * (2 if p == captain_idx else 1)
                for p in selected
                if p in starters_set
            )

        total_cost = float(squad_df["now_cost"].sum())
        logger.info("Optimal squad found (%s). Predicted total: %.1f pts", chip_mode, total_pts)

        return {
            "squad": squad_df.reset_index(drop=True),
            "captain": str(df.loc[captain_idx, "web_name"]),
            "vice_captain": vc_name,
            "predicted_total": round(float(total_pts), 2),
            "total_cost": round(float(total_cost), 1),
            "chip_mode": chip_mode,
            "status": "Optimal",
        }

    # ------------------------------------------------------------------
    # Starting XI selection
    # ------------------------------------------------------------------

    def select_starting_xi(
        self,
        players_df: pd.DataFrame,
        budget: Optional[float] = None,
        *,
        locked_ids: list[int] | None = None,
        excluded_ids: list[int] | None = None,
    ) -> dict:
        """
        Select the optimal starting 11 using ILP.

        Formation constraints (standard FPL rules):
            - Exactly 1 GKP
            - 3-5 DEF
            - 2-5 MID
            - 1-3 FWD
            - Total = 11
        """
        budget_val = float(self.budget if budget is None else budget)
        df = self._prepare_player_pool(players_df).reset_index(drop=True)
        locked, excluded = self._validate_lock_exclude(
            df, budget_val, locked_ids, excluded_ids, is_xi=True
        )
        players = df.index.tolist()

        prob = LpProblem("FPL_XI_Selection", LpMaximize)

        x = {p: _add_binary_var(prob, f"x_{p}") for p in players}
        c = {p: _add_binary_var(prob, f"c_{p}") for p in players}

        # Objective: predicted pts, captain counts double
        points_objective = lpSum(
            float(df.loc[p, "predicted_pts"]) * x[p] + float(df.loc[p, "predicted_pts"]) * c[p]
            for p in players
        )
        prob += points_objective

        # Budget
        prob += lpSum(float(df.loc[p, "now_cost"]) * x[p] for p in players) <= budget_val

        # Exactly 11 players
        prob += lpSum(x[p] for p in players) == STARTING_XI

        # Position constraints
        for pos, (lower, upper) in XI_POSITION_BOUNDS.items():
            pos_idx = df[df["position"] == pos].index.tolist()
            if lower == upper:
                prob += lpSum(x[p] for p in pos_idx) == lower
            else:
                prob += lpSum(x[p] for p in pos_idx) >= lower
                prob += lpSum(x[p] for p in pos_idx) <= upper

        # Max 3 per club
        for team_id in df["team"].unique():
            team_players = df[df["team"] == team_id].index.tolist()
            prob += lpSum(x[p] for p in team_players) <= MAX_PER_CLUB

        # Locked & excluded players
        for p in players:
            pid = int(df.loc[p, "player_id"])
            if pid in locked:
                prob += x[p] == 1
            elif pid in excluded:
                prob += x[p] == 0

        # Exactly one captain, must be in XI
        prob += lpSum(c[p] for p in players) == 1
        for p in players:
            prob += c[p] <= x[p]

        solver = _get_cbc_solver()
        prob.solve(solver)
        if prob.status != 1:
            logger.error("LP solver returned non-optimal status (XI).")
            return {"status": "Infeasible", "xi": pd.DataFrame()}

        selected = [p for p in players if (value(x[p]) or 0.0) > 0.5]
        captain_idx = next(p for p in players if (value(c[p]) or 0.0) > 0.5)

        # Tie-break equal-scoring XIs by lower total cost
        best_points = float(value(points_objective))
        prob += points_objective >= best_points - _TIEBREAK_TOL
        prob.setObjective(-lpSum(float(df.loc[p, "now_cost"]) * x[p] for p in players))
        prob.solve(solver)
        if prob.status == 1:
            selected = [p for p in players if (value(x[p]) or 0.0) > 0.5]
            captain_idx = next(p for p in players if (value(c[p]) or 0.0) > 0.5)

        xi_df = df.loc[selected].copy()
        xi_df["is_captain"] = xi_df.index == captain_idx
        xi_df["is_starter"] = True
        xi_df["bench_order"] = None

        non_cap = xi_df[~xi_df["is_captain"]].sort_values("predicted_pts", ascending=False)
        vc_name = str(non_cap.iloc[0]["web_name"])
        xi_df["is_vice_captain"] = xi_df.index == non_cap.index[0]

        # Derive formation string (DEF-MID-FWD)
        n_def = int((xi_df["position"] == "DEF").sum())
        n_mid = int((xi_df["position"] == "MID").sum())
        n_fwd = int((xi_df["position"] == "FWD").sum())
        formation = f"{n_def}-{n_mid}-{n_fwd}"

        pos_order = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}
        xi_df["pos_order"] = xi_df["position"].map(pos_order)
        xi_df = xi_df.sort_values(["pos_order", "predicted_pts"], ascending=[True, False])
        xi_df = xi_df.drop(columns=["pos_order"])

        total_pts = sum(
            float(df.loc[p, "predicted_pts"]) * (2 if p == captain_idx else 1)
            for p in selected
        )
        total_cost = float(xi_df["now_cost"].sum())

        logger.info("Optimal XI found. Formation: %s. Predicted total: %.1f pts", formation, total_pts)

        return {
            "xi": xi_df.reset_index(drop=True),
            "captain": str(df.loc[captain_idx, "web_name"]),
            "vice_captain": vc_name,
            "formation": formation,
            "predicted_total": round(float(total_pts), 2),
            "total_cost": round(float(total_cost), 1),
            "status": "Optimal",
        }

    # ------------------------------------------------------------------
    # Transfer advisor
    # ------------------------------------------------------------------

    def recommend_transfers(
        self,
        current_squad_ids: list[int],
        players_df: pd.DataFrame,
        free_transfers: int = 1,
        bank: float = 0.0,
        current_players: list[dict] | None = None,
        selling_prices: dict[int, float] | None = None,
        wildcard: bool = False,
        starter_ids: list[int] | None = None,
        captain_id: int | None = None,
        vice_captain_id: int | None = None,
        baseline_players: list[dict] | None = None,
        initial_free_transfers: int | None = None,
    ) -> list[dict]:
        """Rank all legal one/two-transfer moves against the saved lineup.

        Incoming players must be available; unavailable owned players still
        contribute to squad legality and can be sold. Same-position replacements
        keep the outgoing player's lineup/captain slot. Gains score XI + captain,
        less transfer hits; bench replacements therefore score zero before hits.
        Prices and bank are £m. Pass verified owned selling_prices for budgeting;
        the legacy fallback to market price is an estimate only.
        """
        df = self._prepare_player_pool(players_df)
        ids = [int(pid) for pid in current_squad_ids]
        if len(ids) != SQUAD_SIZE or len(set(ids)) != SQUAD_SIZE:
            raise ValueError("Recommendations require 15 distinct owned players.")
        if not set(ids).issubset(set(df.player_id)):
            raise ValueError("Owned players are missing current-season metadata.")
        current = df.set_index("player_id").loc[ids].reset_index()
        if current.position.value_counts().to_dict() != POSITION_COUNTS:
            raise ValueError("Owned squad has invalid positional quotas.")
        if current.team.value_counts().max() > MAX_PER_CLUB:
            raise ValueError("Owned squad exceeds the three-per-club limit.")
        if not np.isfinite(bank) or bank < 0:
            raise ValueError("Bank must be a non-negative finite amount.")
        if int(free_transfers) != free_transfers or not 0 <= free_transfers <= 5:
            raise ValueError("Free transfers must be an integer from 0 to 5.")
        saved = {int(p["player_id"]): p for p in (current_players or [])}
        if current_players is not None and (len(saved) != 15 or set(saved) != set(ids)):
            raise ValueError("Saved squad metadata does not match owned players.")
        if starter_ids is None and saved:
            starter_ids = [pid for pid, p in saved.items() if p.get("bench_order") is None]
            captain_id = captain_id or next((pid for pid, p in saved.items() if p.get("is_captain")), None)
            vice_captain_id = vice_captain_id or next(
                (pid for pid, p in saved.items() if p.get("is_vice_captain")), None
            )
        if starter_ids is None:
            # Older callers have no saved lineup. Make the assumption explicit
            # by using the optimal current XI, rather than scoring all 15.
            xi = self.select_starting_xi(current, budget=float(current.now_cost.sum()) + 0.1)
            if xi["status"] != "Optimal":
                raise ValueError("Cannot derive a legal starting XI.")
            starter_ids = xi["xi"].player_id.tolist()
            captain_id = int(xi["xi"].loc[xi["xi"].is_captain, "player_id"].iloc[0])
        starters = {int(pid) for pid in starter_ids}
        counts = current[current.player_id.isin(starters)].position.value_counts()
        if (
            len(starter_ids) != 11
            or len(starters) != 11
            or not starters.issubset(ids)
            or counts.get("GKP", 0) != 1
            or not 3 <= counts.get("DEF", 0) <= 5
            or not 2 <= counts.get("MID", 0) <= 5
            or not 1 <= counts.get("FWD", 0) <= 3
        ):
            raise ValueError("Recommendations require a legal starting XI.")
        if captain_id not in starters:
            raise ValueError("Captain must belong to the starting XI.")
        if vice_captain_id is not None and (vice_captain_id not in starters or vice_captain_id == captain_id):
            raise ValueError("Vice-captain must be a different starter.")
        prices = {int(k): float(v) for k, v in (selling_prices or {}).items()}
        current_cost_by_id = current.set_index("player_id")["now_cost"].to_dict()
        for row in current.to_dict("records"):
            pid = row["player_id"]
            if pid not in prices:
                prices[pid] = float(saved.get(pid, {}).get("selling_price", row["now_cost"]))
            if not np.isfinite(prices[pid]) or prices[pid] <= 0:
                raise ValueError("Owned selling prices must be positive finite amounts.")
        weights = {pid: (2 if pid == captain_id else 1) if pid in starters else 0 for pid in ids}
        baseline = {int(p["player_id"]): p for p in (baseline_players or [])}
        if baseline and (len(baseline) != 15 or initial_free_transfers is None or not 0 <= initial_free_transfers <= 5):
            raise ValueError("Transfer plan requires its full baseline and initial free transfers.")
        if baseline:
            for pid in ids:
                if pid in baseline:
                    prices[pid] = float(baseline[pid]["selling_price"])
                elif pid in saved and saved[pid].get("purchase_price") is not None:
                    prices[pid] = float(saved[pid]["purchase_price"])
                else:
                    prices[pid] = float(prices.get(pid, current_cost_by_id[pid]))
        current_made = len(set(baseline) - set(ids))
        current_hits = 0 if wildcard or not baseline else 4 * max(0, current_made - initial_free_transfers)
        incoming = df[~df.player_id.isin(ids)].copy()
        if "status" in incoming:
            incoming = incoming[incoming.status == "a"]
        incoming = incoming.reset_index(drop=True)
        if incoming.empty:
            return []
        costs = np.array([
            float(baseline[p["player_id"]]["selling_price"] if p["player_id"] in baseline else p["now_cost"])
            for p in incoming.to_dict("records")
        ])
        restores = incoming.player_id.isin(baseline).to_numpy(dtype=int)
        points = incoming.predicted_pts.to_numpy(dtype=float)
        teams = incoming.team.to_numpy()
        incoming_rows = incoming.to_dict("records")
        current_rows = current.to_dict("records")
        position_indices = {pos: np.flatnonzero(incoming.position.to_numpy() == pos) for pos in POSITION_COUNTS}
        pair_cache = {}
        results = []
        for n in (1, 2):
            hit = 0 if wildcard else max(0, n - free_transfers) * 4
            for out_indexes in combinations(range(15), n):
                outgoing = [current_rows[i] for i in out_indexes]
                out_ids = [p["player_id"] for p in outgoing]
                out_sale = sum(prices[pid] for pid in out_ids)
                max_spend = out_sale + bank
                out_points = sum(p["predicted_pts"] * weights[p["player_id"]] for p in outgoing)
                remaining_counts = current[~current.player_id.isin(out_ids)].team.value_counts().to_dict()
                if n == 1:
                    a = position_indices[outgoing[0]["position"]]
                    b = None
                    total_cost = costs[a]
                    score = points[a] * weights[out_ids[0]]
                    valid = (total_cost <= max_spend + 1e-8) & np.array([
                        remaining_counts.get(team, 0) < MAX_PER_CLUB for team in teams[a]
                    ], dtype=bool)
                else:
                    positions = tuple(p["position"] for p in outgoing)
                    if positions not in pair_cache:
                        first, second = [position_indices[pos] for pos in positions]
                        if positions[0] == positions[1]:
                            i, j = np.triu_indices(len(first), k=1)
                            pair_cache[positions] = first[i], first[j]
                        else:
                            pair_cache[positions] = np.repeat(first, len(second)), np.tile(second, len(first))
                    a, b = pair_cache[positions]
                    w0, w1 = [weights[pid] for pid in out_ids]
                    if positions[0] == positions[1] and w0 != w1:
                        # Assign the better replacement to the more valuable
                        # starter/captain slot; both orders are legal here.
                        swap = (points[a] - points[b]) * (w0 - w1) < 0
                        a, b = np.where(swap, b, a), np.where(swap, a, b)
                    total_cost = costs[a] + costs[b]
                    score = points[a] * w0 + points[b] * w1
                    count_a = np.array([remaining_counts.get(team, 0) for team in teams[a]])
                    count_b = np.array([remaining_counts.get(team, 0) for team in teams[b]])
                    valid = (
                        (total_cost <= max_spend + 1e-8)
                        & (count_a + 1 + (teams[a] == teams[b]) <= MAX_PER_CLUB)
                        & (count_b + 1 <= MAX_PER_CLUB)
                    )
                legal = np.flatnonzero(valid)
                if not len(legal):
                    continue
                hits = np.full(len(score), hit, dtype=int)
                if baseline and not wildcard:
                    made = current_made + sum(pid in baseline for pid in out_ids) - restores[a]
                    if b is not None:
                        made = made - restores[b]
                    hits = 4 * np.maximum(0, made - initial_free_transfers) - current_hits
                # Exact top 20 per outgoing combination is sufficient for the
                # global top 20; no candidate is discarded by ID or price rank.
                ranked = legal[np.lexsort((total_cost[legal], -(score[legal] - hits[legal])))[:20]]
                for k in ranked:
                    in_indexes = [int(a[k])] if b is None else [int(a[k]), int(b[k])]
                    replacements = [incoming_rows[i] for i in in_indexes]
                    gross_gain = float(score[k] - out_points)
                    move_hit = int(hits[k])
                    net_gain = gross_gain - move_hit
                    results.append({
                        "n_transfers": n,
                        "transfers_out": [p["web_name"] for p in outgoing],
                        "transfers_in": [p["web_name"] for p in replacements],
                        "transfers_out_ids": out_ids,
                        "transfers_in_ids": [p["player_id"] for p in replacements],
                        "out_pts": round(float(out_points), 2),
                        "in_pts": round(float(score[k]), 2),
                        "gross_gain": round(gross_gain, 2),
                        "hit": move_hit,
                        "net_gain": round(net_gain, 2),
                        "cost_change": round(float(total_cost[k] - out_sale), 1),
                        "bank_after": round(float(max_spend - total_cost[k]), 1),
                        "is_recommended": net_gain > 0,
                        "selling_prices_verified": selling_prices is not None,
                        "_score": net_gain,
                    })
        results.sort(key=lambda r: (-r["_score"], r["cost_change"], r["n_transfers"]))
        best = results[:20]
        for result in best:
            del result["_score"]
        return best
