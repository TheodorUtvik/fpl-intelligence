"""
Tests for src/models/optimize.py — the ILP squad/XI selector must
actually respect FPL's real constraints, not just "run without crashing".
"""

import warnings
from itertools import combinations, permutations

import numpy as np
import pandas as pd
import pytest

from src.models.optimize import (
    MAX_PER_CLUB,
    POSITION_COUNTS,
    STARTING_XI,
    FPLOptimizer,
)


def _player_pool() -> pd.DataFrame:
    """
    A synthetic pool with enough depth per position, spread across 6 teams
    (so a 15-man squad — 3 per team max — is actually reachable), and cheap
    enough overall that a feasible squad exists comfortably under £100m.
    """
    rows = []
    pid = 1
    teams = list(range(1, 7))
    counts = {"GKP": 6, "DEF": 12, "MID": 12, "FWD": 8}
    base_cost = {"GKP": 4.5, "DEF": 4.5, "MID": 5.5, "FWD": 5.5}
    for pos, n in counts.items():
        for i in range(n):
            rows.append({
                "player_id": pid,
                "web_name": f"{pos}{i}",
                "position": pos,
                "team": teams[i % len(teams)],
                "now_cost": base_cost[pos] + (i % 4) * 0.5,
                "predicted_pts": 2.0 + (i % 7) * 0.7,
                "status": "a",
            })
            pid += 1
    return pd.DataFrame(rows)


def test_select_squad_respects_all_constraints():
    players = _player_pool()
    result = FPLOptimizer(budget=100.0).select_squad(players)

    assert result["status"] == "Optimal"
    squad = result["squad"]
    assert len(squad) == 15
    assert squad["now_cost"].sum() <= 100.0 + 1e-6

    for pos, count in POSITION_COUNTS.items():
        assert (squad["position"] == pos).sum() == count

    team_counts = squad["team"].value_counts()
    assert (team_counts <= MAX_PER_CLUB).all()

    assert squad["is_captain"].sum() == 1
    captain_pts = squad.loc[squad["is_captain"], "predicted_pts"].iloc[0]
    expected_total = squad.loc[squad.is_starter, "predicted_pts"].sum() + captain_pts
    assert result["predicted_total"] == pytest.approx(expected_total, abs=0.01)
    assert squad.is_starter.sum() == 11
    assert squad.loc[squad.is_vice_captain, "is_starter"].all()
    assert sorted(squad.loc[~squad.is_starter, "bench_order"]) == [1, 2, 3, 4]


def test_select_starting_xi_respects_formation_and_size():
    players = _player_pool()
    result = FPLOptimizer(budget=100.0).select_starting_xi(players)

    assert result["status"] == "Optimal"
    xi = result["xi"]
    assert len(xi) == STARTING_XI
    assert xi["now_cost"].sum() <= 100.0 + 1e-6

    n_gkp = (xi["position"] == "GKP").sum()
    n_def = (xi["position"] == "DEF").sum()
    n_mid = (xi["position"] == "MID").sum()
    n_fwd = (xi["position"] == "FWD").sum()
    assert n_gkp == 1
    assert 3 <= n_def <= 5
    assert 2 <= n_mid <= 5
    assert 1 <= n_fwd <= 3
    assert n_gkp + n_def + n_mid + n_fwd == STARTING_XI

    team_counts = xi["team"].value_counts()
    assert (team_counts <= MAX_PER_CLUB).all()
    assert result["formation"] == f"{n_def}-{n_mid}-{n_fwd}"


def test_select_squad_infeasible_budget_does_not_crash():
    players = _player_pool()
    result = FPLOptimizer(budget=1.0).select_squad(players)

    assert result["status"] == "Infeasible"
    assert result["squad"].empty


def _owned_pool():
    positions = ["GKP"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
    return pd.DataFrame([
        {"player_id": i, "web_name": f"p{i}", "position": pos,
         "team": (i - 1) // 3 + 1, "now_cost": 5.0, "predicted_pts": 4.0, "status": "a"}
        for i, pos in enumerate(positions, 1)
    ])


STARTERS = [1, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14]


def _advise(pool, **kwargs):
    return FPLOptimizer().recommend_transfers(
        list(range(1, 16)), pool, starter_ids=STARTERS, captain_id=8, **kwargs
    )


def _add(pool, pid, pos="DEF", pts=5, cost=5, team=10):
    return pd.concat([pool, pd.DataFrame([{
        "player_id": pid, "web_name": f"p{pid}", "position": pos,
        "team": team, "now_cost": cost, "predicted_pts": pts, "status": "a",
    }])], ignore_index=True)


def test_advisor_finds_best_player_beyond_first_50_ids():
    pool = _owned_pool()
    for pid in range(16, 66):
        pool = _add(pool, pid, pts=1)
    pool = _add(pool, 66, pts=30)
    results = _advise(pool)
    assert results[0]["net_gain"] == 26
    assert 66 in results[0]["transfers_in_ids"]


def test_unavailable_owned_players_still_count_toward_club_limit():
    pool = _owned_pool()
    pool.loc[pool.player_id == 1, "status"] = "i"
    pool = _add(pool, 16, pts=30, team=1)
    results = _advise(pool)
    assert results
    for rec in results:
        final = pool[pool.player_id.isin((set(range(1, 16)) - set(rec["transfers_out_ids"])) | set(rec["transfers_in_ids"]))]
        assert final.team.value_counts().max() <= 3


def test_advisor_scores_bench_zero_and_captain_twice():
    results = _advise(_add(_owned_pool(), 16, pos="GKP", pts=9), free_transfers=0)
    bench = next(r for r in results if r["transfers_out_ids"] == [2])
    assert bench["gross_gain"] == 0
    assert bench["net_gain"] == -4
    results = _advise(_add(_owned_pool(), 16, pos="MID", pts=9))
    captain = next(r for r in results if r["transfers_out_ids"] == [8])
    assert captain["gross_gain"] == 10


def test_budget_uses_owned_selling_prices_not_market_cost():
    prices = {i: 4.0 for i in range(1, 16)}
    results = _advise(_add(_owned_pool(), 16, cost=5), selling_prices=prices, bank=0.5)
    assert results == []
    results = _advise(_add(_owned_pool(), 16, cost=5), selling_prices=prices, bank=1.0)
    assert results
    assert all(r["bank_after"] == 0 for r in results)
    assert all(r["cost_change"] == 1 for r in results)


def test_two_transfer_funding_at_zero_ft_and_wildcard_hits():
    pool = _add(_owned_pool(), 16, "MID", pts=20, cost=7)
    pool = _add(pool, 17, "DEF", pts=4, cost=3)
    results = _advise(pool, free_transfers=0)
    best = results[0]
    assert best["n_transfers"] == 2
    assert set(best["transfers_in_ids"]) == {16, 17}
    assert best["hit"] == 8
    assert best["net_gain"] == 24
    wildcard = _advise(pool, free_transfers=0, wildcard=True)[0]
    assert wildcard["hit"] == 0
    assert wildcard["net_gain"] == 32


@pytest.mark.parametrize("ids", [list(range(1, 15)), [1] * 15, list(range(2, 17))])
def test_recommendations_reject_incomplete_duplicate_or_unknown_owned_squad(ids):
    with pytest.raises(ValueError):
        FPLOptimizer().recommend_transfers(ids, _owned_pool())


def test_squad_optimizer_does_not_pay_for_bench_points():
    pool = _owned_pool()
    pool.loc[pool.position == "GKP", "predicted_pts"] = [20, 0]
    pool.loc[pool.player_id == 2, "now_cost"] = 4
    pool = _add(pool, 16, "GKP", pts=19, cost=10)
    result = FPLOptimizer().select_squad(pool, budget=100)
    assert result["status"] == "Optimal"
    assert set(result["squad"].loc[result["squad"].position == "GKP", "player_id"]) == {1, 2}
    assert result["predicted_total"] == 80  # 20 + ten 4s, plus captain's 20


def test_advisor_matches_independent_exhaustive_lineup_scoring():
    """Check ranked optimal gains using an intentionally simple brute force.

    Mixed captain/bench slots, an injured owned player, club conflicts and
    tight owned selling prices make this sensitive to assignment and legality.
    """
    pool = _owned_pool()
    pool.loc[pool.player_id == 3, "status"] = "i"
    for args in [(16, "MID", 9, 6, 1), (17, "DEF", 3, 3, 1),
                 (18, "DEF", 12, 7, 8), (19, "GKP", 7, 4, 9),
                 (20, "MID", 6, 4, 8), (21, "FWD", 6, 6, 10)]:
        pool = _add(pool, *args)
    prices = {i: 4.8 for i in range(1, 16)}
    results = _advise(pool, selling_prices=prices, bank=0.4, free_transfers=0)
    by_id = pool.set_index("player_id").to_dict("index")
    weights = {pid: 2 if pid == 8 else int(pid in STARTERS) for pid in range(1, 16)}
    brute = []
    for n in (1, 2):
        for out in combinations(range(1, 16), n):
            for incoming in permutations(range(16, 22), n):
                if any(by_id[o]["position"] != by_id[i]["position"] for o, i in zip(out, incoming)):
                    continue
                total = sum(by_id[i]["now_cost"] for i in incoming)
                if total > sum(prices[o] for o in out) + 0.4 + 1e-8:
                    continue
                squad = (set(range(1, 16)) - set(out)) | set(incoming)
                club_counts = pd.Series([by_id[i]["team"] for i in squad]).value_counts()
                if club_counts.max() > 3:
                    continue
                gain = sum((by_id[i]["predicted_pts"] - by_id[o]["predicted_pts"]) * weights[o]
                           for o, i in zip(out, incoming)) - 4 * n
                brute.append((gain, out, incoming))
    assert results[0]["net_gain"] == max(g for g, _, _ in brute)
    for rec in results:
        matching = [gain for gain, out, incoming in brute
                    if list(out) == rec["transfers_out_ids"] and list(incoming) == rec["transfers_in_ids"]]
        assert rec["net_gain"] in matching


def test_missing_status_remains_eligible_for_synthetic_or_legacy_callers():
    pool = _add(_owned_pool(), 16, pts=9).drop(columns="status")
    assert _advise(pool)[0]["net_gain"] == 5


def test_advisor_revising_plan_uses_baseline_budget_and_refunds_hits():
    pool = _add(_owned_pool(), 16, 'DEF', pts=4, cost=5)
    originals = [{'player_id':i, 'selling_price':4.5 if i==3 else 5.0} for i in range(1,16)]
    ids = [16 if i==3 else i for i in range(1,16)]
    bench = {2:1,6:2,7:3,12:4}
    saved = [{'player_id':pid,'purchase_price':5.,'selling_price':5.,'bench_order':bench.get(pid),
              'is_captain':pid==8,'is_vice_captain':pid==9} for pid in ids]
    results = FPLOptimizer().recommend_transfers(ids,pool,free_transfers=0,bank=0.,
        current_players=saved,baseline_players=originals,initial_free_transfers=0)
    restore = next(r for r in results if r['transfers_out_ids']==[16] and r['transfers_in_ids']==[3])
    assert restore['hit']==-4
    assert restore['bank_after']==.5
    assert restore['net_gain']==restore['gross_gain']+4


def test_optimizer_emits_zero_pulp_deprecation_warnings():
    players = _player_pool()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_squad = FPLOptimizer(budget=100.0).select_squad(players)
        res_xi = FPLOptimizer(budget=100.0).select_starting_xi(players)
    assert res_squad["status"] == "Optimal"
    assert res_xi["status"] == "Optimal"
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == []


def test_optimizer_returns_native_python_floats_from_float32_inputs():
    players = _player_pool()
    players["predicted_pts"] = players["predicted_pts"].astype(np.float32)
    players["now_cost"] = players["now_cost"].astype(np.float32)

    res_squad = FPLOptimizer(budget=100.0).select_squad(players)
    res_xi = FPLOptimizer(budget=100.0).select_starting_xi(players)
    assert type(res_squad["predicted_total"]) is float
    assert type(res_squad["total_cost"]) is float
    assert type(res_xi["predicted_total"]) is float
    assert type(res_xi["total_cost"]) is float


def test_select_squad_bench_boost_maximizes_all_15_plus_captain():
    pool = _owned_pool()
    pool.loc[pool.position == "GKP", "predicted_pts"] = [20.0, 0.0]
    pool.loc[pool.player_id == 2, "now_cost"] = 4.0
    pool = _add(pool, 16, "GKP", pts=19.0, cost=10.0)

    # Standard ignores bench keeper 16; Bench Boost picks 16 because all 15 score.
    std = FPLOptimizer(budget=100.0).select_squad(pool, chip_mode="standard")
    bb = FPLOptimizer(budget=100.0).select_squad(pool, chip_mode="bench_boost")
    assert std["status"] == "Optimal"
    assert bb["status"] == "Optimal"
    assert 16 not in set(std["squad"]["player_id"])
    assert 16 in set(bb["squad"]["player_id"])
    cap_pts = bb["squad"].loc[bb["squad"]["is_captain"], "predicted_pts"].iloc[0]
    assert bb["predicted_total"] == pytest.approx(float(bb["squad"]["predicted_pts"].sum() + cap_pts), abs=0.01)


def test_select_squad_free_hit_mode_and_invalid_chip_mode():
    players = _player_pool()
    fh = FPLOptimizer(budget=100.0).select_squad(players, chip_mode="free_hit")
    assert fh["status"] == "Optimal"
    assert fh["chip_mode"] == "free_hit"
    with pytest.raises(ValueError, match="Unsupported chip_mode"):
        FPLOptimizer().select_squad(players, chip_mode="triple_captain")


def test_select_squad_and_xi_respect_locked_and_excluded_ids():
    players = _player_pool()
    # Pick a low-scoring player to force-lock, and the top-scoring player to exclude.
    top_pid = int(players.sort_values("predicted_pts", ascending=False).iloc[0]["player_id"])
    low_pid = int(players.sort_values("predicted_pts", ascending=True).iloc[0]["player_id"])

    res_squad = FPLOptimizer(budget=100.0).select_squad(
        players, locked_ids=[low_pid], excluded_ids=[top_pid]
    )
    assert res_squad["status"] == "Optimal"
    squad_ids = set(res_squad["squad"]["player_id"])
    assert low_pid in squad_ids
    assert top_pid not in squad_ids

    res_xi = FPLOptimizer(budget=100.0).select_starting_xi(
        players, locked_ids=[low_pid], excluded_ids=[top_pid]
    )
    assert res_xi["status"] == "Optimal"
    xi_ids = set(res_xi["xi"]["player_id"])
    assert low_pid in xi_ids
    assert top_pid not in xi_ids


def test_locked_and_excluded_validation_raises_clear_value_errors():
    players = _player_pool()
    opt = FPLOptimizer(budget=100.0)

    # Overlap
    with pytest.raises(ValueError, match="both locked and excluded"):
        opt.select_squad(players, locked_ids=[1], excluded_ids=[1])

    # Unknown locked player
    with pytest.raises(ValueError, match="unavailable"):
        opt.select_squad(players, locked_ids=[99999])

    # Over budget
    with pytest.raises(ValueError, match="exceeding the £5.0m budget"):
        opt.select_squad(players, budget=5.0, locked_ids=[1, 2])

    # Too many from one club (> 3)
    same_club = players[players["team"] == 1]["player_id"].head(4).tolist()
    with pytest.raises(ValueError, match="maximum of 3"):
        opt.select_squad(players, locked_ids=same_club)

    # Too many GKP for 15-man squad (> 2) or XI (> 1)
    gkps = players[players["position"] == "GKP"]["player_id"].head(3).tolist()
    with pytest.raises(ValueError, match="GKP limit"):
        opt.select_squad(players, locked_ids=gkps)
    with pytest.raises(ValueError, match="GKP limit"):
        opt.select_starting_xi(players, locked_ids=gkps[:2])


def test_recommend_transfers_with_baseline_without_current_players_no_keyerror():
    pool = _add(_owned_pool(), 16, "DEF", pts=6, cost=5)
    originals = [{"player_id": i, "selling_price": 4.5 if i == 3 else 5.0} for i in range(1, 16)]
    # Squad already contains player 16 (not in baseline), while current_players is omitted (None).
    ids = [16 if i == 3 else i for i in range(1, 16)]
    starters = [16 if i == 3 else i for i in STARTERS]

    results = FPLOptimizer().recommend_transfers(
        ids,
        pool,
        free_transfers=0,
        bank=0.5,
        starter_ids=starters,
        captain_id=8,
        baseline_players=originals,
        initial_free_transfers=0,
    )
    assert isinstance(results, list)
    restore = next(r for r in results if r["transfers_out_ids"] == [16] and r["transfers_in_ids"] == [3])
    assert restore["hit"] == -4
