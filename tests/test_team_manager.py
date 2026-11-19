"""
Tests for app/team_manager.py:
  - fetch_squad_from_fpl's error handling for the FPL picks endpoint
    (503 during GW rollover, 404 for a bad team ID, malformed JSON).
  - apply_transfer/undo_transfer round-trip against an isolated SQLite
    DB (never the real data/fpl.db).
"""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests

import app.db as db
import app.team_manager as tm


@pytest.fixture
def isolated_db(tmp_path: Path, monkeypatch):
    """Point app.db at a throwaway SQLite file for the duration of the test."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test_fpl.db")
    db.init_db()
    return db.DEFAULT_USER_ID


class TestFetchSquadFromFpl:
    def _resp(self, status_code, json_value=None, json_raises=False):
        resp = Mock()
        resp.status_code = status_code
        if json_raises:
            resp.json.side_effect = ValueError("not JSON")
        else:
            resp.json.return_value = json_value
        resp.raise_for_status = Mock()
        return resp

    def test_503_raises_friendly_maintenance_message(self):
        with patch("app.team_manager.requests.get", return_value=self._resp(503)):
            with pytest.raises(RuntimeError, match="being updated"):
                tm.fetch_squad_from_fpl(12345, gw=1)

    def test_404_raises_friendly_not_found_message(self):
        with patch("app.team_manager.requests.get", return_value=self._resp(404)):
            with pytest.raises(RuntimeError, match="not found"):
                tm.fetch_squad_from_fpl(12345, gw=1)

    def test_non_json_response_raises_runtime_error(self):
        with patch("app.team_manager.requests.get", return_value=self._resp(200, json_raises=True)):
            with pytest.raises(RuntimeError, match="unexpected response"):
                tm.fetch_squad_from_fpl(12345, gw=1)

    def test_malformed_json_missing_picks_raises_runtime_error(self):
        resp = self._resp(200, json_value={"detail": "Not found."})
        with patch("app.team_manager.requests.get", return_value=resp):
            with pytest.raises(RuntimeError, match="Not found"):
                tm.fetch_squad_from_fpl(12345, gw=1)

    def test_success_returns_picks_and_bank(self):
        resp = self._resp(200, json_value={
            "picks": [{"element": 1, "position": 1}],
            "entry_history": {"bank": 15},
            "active_chip": None,
        })
        with patch("app.team_manager.requests.get", return_value=resp):
            data = tm.fetch_squad_from_fpl(12345, gw=1)
        assert data["picks"] == [{"element": 1, "position": 1}]
        assert data["bank"] == pytest.approx(1.5)  # tenths -> £m



@pytest.fixture
def catalog(monkeypatch):
    positions = ["GKP"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
    rows = {pid: {"id": pid, "position": pos, "team": (pid-1) % 5 + 1,
                  "now_cost": 5.0, "status": "a"}
            for pid, pos in enumerate(positions, 1)}
    for pid, pos in [(16, "DEF"), (17, "MID"), (18, "GKP"), (19, "FWD"), (20, "DEF")]:
        rows[pid] = {"id": pid, "position": pos, "team": 1 if pid == 20 else 6,
                     "now_cost": 5.0, "status": "a"}
    monkeypatch.setattr(tm, "_canonical_players", lambda: rows)
    monkeypatch.setattr(tm, "_planning_context", lambda: ("2026-27", 6))
    monkeypatch.setattr(tm, "_prediction_map", lambda: {pid: float(pid) for pid in rows})
    return rows


@pytest.fixture
def squad(isolated_db, catalog):
    bench = {2: 1, 6: 2, 7: 3, 12: 4}
    picks = [{"player_id": pid, "purchase_price": 0.0, "selling_price": 5.0,
              "is_captain": int(pid == 8), "is_vice_captain": int(pid == 9),
              "bench_order": bench.get(pid)} for pid in range(1, 16)]
    tm.save_team(picks, 2.0, 1, 888630, is_original=True,
                 season="2026-27", imported_gw=5, plan_gw=6, finances_confirmed=True)
    return tm.load_team()


def assert_unchanged(before):
    after = tm.load_team()
    assert after["players"] == before["players"]
    for key in ("bank", "free_transfers", "transfers_made", "wildcard", "history_count", "revision"):
        assert after[key] == before[key]


def test_fresh_and_deleted_database_never_seeds_demo(isolated_db):
    assert tm.load_team() is None
    db.init_db()
    assert tm.load_team() is None


def test_delete_and_restart_preserves_empty(squad):
    tm.delete_team()
    db.init_db()
    assert tm.load_team() is None


def test_transfer_persists_then_full_undo_restores(squad, catalog):
    catalog[16]["now_cost"] = 6.5
    row_id = next(p["id"] for p in squad["players"] if p["player_id"] == 3)
    result = tm.apply_transfer(3, 16, 6.5)
    assert result["bank"] == .5
    assert result["free_transfers"] == 0
    assert result["transfers_made"] == 1
    assert result["history_count"] == 1
    assert next(p["id"] for p in result["players"] if p["player_id"] == 16) == row_id
    assert tm.load_team()["history_count"] == 1
    tm.undo_transfer(result["undo"])
    restored = tm.load_team()
    assert restored["players"] == squad["players"]
    assert restored["bank"] == 2
    assert restored["free_transfers"] == 1


@pytest.mark.parametrize("out_pid,in_pid,price,error", [
    (3, 4, 5, "already"), (3, 17, 5, "same position"),
    (3, 20, 5, "at most 3"), (99, 16, 5, "no longer"),
    (3, 99, 5, "missing"), (3, 16, .1, "price has changed"),
    (3, 16, float("nan"), "increments"),
])
def test_invalid_transfer_rolls_back(squad, out_pid, in_pid, price, error):
    with pytest.raises(ValueError, match=error):
        tm.apply_transfer(out_pid, in_pid, price)
    assert_unchanged(squad)


def test_overspending_rejected(squad, catalog):
    catalog[16]["now_cost"] = 7.1
    with pytest.raises(ValueError, match="Insufficient"):
        tm.apply_transfer(3, 16, 7.1)
    assert_unchanged(squad)


def test_money_uses_tenths_and_confirmed_sale(squad, catalog):
    catalog[16]["now_cost"] = 5.3
    tm.configure_plan(.2, 1, {p["player_id"]: 5 for p in squad["players"]})
    with pytest.raises(ValueError, match="Insufficient"):
        tm.apply_transfer(3, 16, 5.3)
    tm.configure_plan(.3, 1, {p["player_id"]: 5 for p in squad["players"]})
    assert tm.apply_transfer(3, 16, 5.3)["bank"] == 0


def test_unconfirmed_finances_block_transfers(squad):
    with db.get_conn() as conn:
        conn.execute("UPDATE team_meta SET finances_confirmed=0")
    assert tm.load_team()["validation_errors"] == []
    with pytest.raises(ValueError, match="Confirm your current squad"):
        tm.apply_transfer(3, 16, 5)
    prices = {p["player_id"]: 4.9 for p in squad["players"]}
    state = tm.configure_plan(1, 5, prices, wildcard=True)
    assert state["finances_confirmed"]
    assert state["wildcard"]
    assert state["free_transfers"] == 5
    assert tm.apply_transfer(3, 16, 5)["bank"] == .9


@pytest.mark.parametrize("bank,ft,sale", [(float("nan"), 1, 5), (-1, 1, 5),
    (.01, 1, 5), (0, 6, 5), (0, 1.5, 5), (0, 1, 5.1), (0, 1, 0), (0, 1, float("inf"))])
def test_invalid_finance_confirmation_rolls_back(squad, bank, ft, sale):
    with pytest.raises(ValueError):
        tm.configure_plan(bank, ft, {p["player_id"]: sale for p in squad["players"]})
    assert_unchanged(squad)


def test_confirm_all_fifteen_sale_prices(squad):
    with pytest.raises(ValueError, match="all 15"):
        tm.configure_plan(0, 1, {1: 5})


def test_cannot_reconfigure_finances_after_transfer(squad):
    tm.apply_transfer(3, 16, 5)
    before = tm.load_team()
    with pytest.raises(ValueError, match="Restore"):
        tm.configure_plan(99, 5, {p["player_id"]: 5 for p in before["players"]})
    assert_unchanged(before)


def test_wildcard_toggle_recomputes_hits_retains_ft_and_undo(squad):
    tm.apply_transfer(3, 16, 5)
    state = tm.apply_transfer(8, 17, 5)
    assert state["hit_points"] == 4
    assert state["free_transfers"] == 0
    state = tm.set_wildcard(True)
    assert state["hit_points"] == 0
    assert state["free_transfers"] == 1
    assert tm.load_team()["wildcard"]
    state = tm.set_wildcard(False)
    assert state["hit_points"] == 4
    assert state["transfers_made"] == 2
    assert state["free_transfers"] == 0
    state = tm.undo_last_action()
    assert state["wildcard"] and state["hit_points"] == 0
    assert state["free_transfers"] == 1


def test_transfer_swap_then_undo_restores_entire_action_sequence(squad):
    transferred = tm.apply_transfer(8, 17, 5)
    swapped = tm.swap_positions(12, 17)
    assert len([p for p in swapped["players"] if p["bench_order"] is None]) == 11
    assert swapped["history_count"] == 2
    restored_transfer = tm.undo_last_action()
    assert restored_transfer["players"] == transferred["players"]
    original = tm.undo_last_action()
    assert original["players"] == squad["players"]
    assert original["history_count"] == 0
    assert sum(p["is_captain"] for p in original["players"]) == 1


def test_benching_only_vice_preserves_captain(squad):
    state = tm.swap_positions(12, 9)
    assert next(p["player_id"] for p in state["players"] if p["is_captain"]) == 8
    assert next(p for p in state["players"] if p["is_vice_captain"])["bench_order"] is None


@pytest.mark.parametrize("bench,starter", [(2, 3), (6, 1), (6, 7), (3, 8), (2, 99)])
def test_invalid_swap_is_atomic(squad, bench, starter):
    with pytest.raises(ValueError):
        tm.swap_positions(bench, starter)
    assert_unchanged(squad)


def test_minimum_formation_cannot_be_broken(squad):
    with pytest.raises(ValueError, match="Starting XI"):
        tm.swap_positions(12, 3)
    assert_unchanged(squad)


def test_captain_and_bench_order_have_full_undo(squad):
    state = tm.set_captaincy(15, 14)
    assert state["impact"] == 7
    state = tm.set_bench_order([12, 7, 6])
    assert {p["player_id"]: p["bench_order"] for p in state["players"] if p["bench_order"]} == {2:1, 6:4, 7:3, 12:2}
    state = tm.undo_last_action()
    assert next(p for p in state["players"] if p["player_id"] == 6)["bench_order"] == 2
    state = tm.undo_last_action()
    assert state["players"] == squad["players"]


@pytest.mark.parametrize("cap,vice", [(8,8),(2,8),(8,99)])
def test_captain_must_be_unique_starter(squad, cap, vice):
    with pytest.raises(ValueError):
        tm.set_captaincy(cap, vice)
    assert_unchanged(squad)


def test_bench_order_rejects_duplicates_and_goalkeeper(squad):
    for order in ([6,6,12], [2,6,7], [6,7]):
        with pytest.raises(ValueError):
            tm.set_bench_order(order)
    assert_unchanged(squad)


def test_bench_and_captain_impacts_use_xi_and_hits(squad):
    state = tm.apply_transfer(6,16,5)
    assert state["impact"] == 0
    state = tm.apply_transfer(8,17,5)
    assert state["impact"] == 2*(17-8)-4
    assert state["expected_pts"] == state["gross_expected_pts"]-4
    tm.restore_original_squad()
    state = tm.load_team()
    assert state["players"] == squad["players"]
    assert state["history_count"] == state["transfers_made"] == state["hit_points"] == state["impact"] == 0


def test_confirm_after_lineup_change_preserves_import_baseline(squad):
    tm.swap_positions(12, 9)
    state = tm.configure_plan(.5, 2, {p["player_id"]:4.8 for p in squad["players"]}, wildcard=True)
    assert state["impact"] == 3
    tm.restore_original_squad()
    restored = tm.load_team()
    assert next(p for p in restored["players"] if p["player_id"] == 12)["bench_order"] == 4
    assert restored["bank"] == .5
    assert restored["free_transfers"] == 2
    assert restored["wildcard"]
    assert restored["finances_confirmed"]
    assert all(p["selling_price"] == 4.8 for p in restored["players"])


def test_cancelled_planned_transfer_restores_original_sale_value(squad):
    prices = {p["player_id"]:5 for p in squad["players"]}
    prices[3] = 4.5
    tm.configure_plan(2, 5, prices)
    assert tm.apply_transfer(3,16,5)["bank"] == 1.5
    state = tm.apply_transfer(16,3,5)
    assert state["bank"] == 2.0
    assert state["transfers_made"] == 0
    assert next(p for p in state["players"] if p["player_id"] == 3)["selling_price"] == 4.5
    assert tm.apply_transfer(3,16,5)["bank"] == 1.5


@pytest.mark.parametrize("field,value", [("season", None), ("season", "2025-26"), ("plan_gw", 5),
    ("imported_gw", None), ("plan_deadline", "2020-01-01T00:00:00Z")])
def test_legacy_or_stale_plan_preserved_but_rejected(squad, field, value):
    with db.get_conn() as conn:
        conn.execute(f"UPDATE team_meta SET {field}=?", (value,))
    saved = tm.load_team()
    assert len(saved["players"]) == 15
    assert saved["validation_errors"]
    with pytest.raises(ValueError):
        tm.apply_transfer(3,16,5)


def test_missing_metadata_player_never_disappears(squad, catalog):
    del catalog[3]
    state = tm.load_team()
    assert len(state["players"]) == 15
    assert any("missing" in e for e in state["validation_errors"])
    with pytest.raises(ValueError):
        tm.swap_positions(12,9)


def test_stale_revision_rejected_for_all_actions(squad):
    revision = squad["revision"]
    tm.set_wildcard(True, expected_revision=revision)
    before = tm.load_team()
    actions = [lambda: tm.apply_transfer(3,16,5,expected_revision=revision),
        lambda: tm.swap_positions(12,9,expected_revision=revision),
        lambda: tm.set_captaincy(15,14,expected_revision=revision),
        lambda: tm.set_bench_order([12,7,6],expected_revision=revision),
        lambda: tm.set_wildcard(False,expected_revision=revision),
        lambda: tm.configure_plan(0,1,{p["player_id"]:5 for p in squad["players"]},expected_revision=revision),
        lambda: tm.undo_last_action(expected_revision=revision),
        lambda: tm.restore_original_squad(expected_revision=revision)]
    for action in actions:
        with pytest.raises(ValueError, match="another tab"):
            action()
        assert_unchanged(before)


def test_save_partial_or_invalid_squad_rejected(squad):
    with pytest.raises(ValueError, match="15 unique"):
        tm.save_team(squad["players"][:2],0,1,season="2026-27",imported_gw=5,plan_gw=6)
    assert_unchanged(squad)


def test_import_historical_unknown_prices_and_deadline(squad, monkeypatch):
    public = [{"element": p["player_id"], "position": 11+p["bench_order"] if p["bench_order"] else i,
               "is_captain":p["is_captain"], "is_vice_captain":p["is_vice_captain"]}
              for i,p in enumerate(sorted(squad["players"],key=lambda p: p["bench_order"] or 0),1)]
    monkeypatch.setattr(tm, "_live_event_context", lambda:("2026-27",6,"2099-01-01T00:00:00Z"))
    fetch = Mock(return_value={"picks":public,"bank":.4,"active_chip":None})
    monkeypatch.setattr(tm,"fetch_squad_from_fpl",fetch)
    state = tm.import_team_from_fpl(1234, free_transfers=2)
    fetch.assert_called_once_with(1234,5)
    assert state["bank"] == .4
    assert state["plan_gw"] == 6 and state["imported_gw"] == 5
    assert not state["finances_confirmed"]
    assert state["validation_errors"] == []
    assert state["has_original"]
    assert all(p["purchase_price"] == 0 for p in state["players"])
    with pytest.raises(ValueError, match="Confirm"):
        tm.apply_transfer(3,16,5)


def test_failed_or_freehit_import_preserves_existing_squad(squad,monkeypatch):
    monkeypatch.setattr(tm,"_live_event_context",lambda:("2026-27",6,"2099-01-01T00:00:00Z"))
    monkeypatch.setattr(tm,"fetch_squad_from_fpl",lambda *a:{"picks":[],"bank":0,"active_chip":"freehit"})
    with pytest.raises(ValueError,match="Free Hit"):
        tm.import_team_from_fpl(1234)
    assert_unchanged(squad)
    monkeypatch.setattr(tm,"_live_event_context",lambda:("2027-28",6,"2099-01-01T00:00:00Z"))
    with pytest.raises(ValueError,match="different season"):
        tm.import_team_from_fpl(1234)
    assert_unchanged(squad)


def test_migration_retains_legacy_unknown_identity(tmp_path,monkeypatch,catalog):
    monkeypatch.setattr(db,"DB_PATH",tmp_path/"old.db")
    with db.get_conn() as conn:
        conn.executescript(db._SCHEMA)
        conn.execute("INSERT INTO users(user_id,username) VALUES(123,'legacy')")
        conn.execute("INSERT INTO teams(user_id,player_id,purchase_price,selling_price) VALUES(123,1,5,5)")
        conn.execute("INSERT INTO team_meta(user_id,bank_balance) VALUES(123,2)")
    db.init_db()
    state = tm.load_team()
    assert len(state["players"]) == 1 and state["bank"] == 2
    assert state["validation_errors"]
    assert not state["finances_confirmed"]


def test_revising_transfer_back_to_original_restores_budget_and_no_hits(squad, catalog):
    prices = {p['player_id']: 5.0 for p in squad['players']}
    prices[3] = 4.8
    tm.configure_plan(2.0, 0, prices)
    original = tm.load_team()
    tm.apply_transfer(3, 16, 5.0)
    revised = tm.apply_transfer(16, 3, 5.0)
    assert revised['bank'] == original['bank']
    assert revised['transfers_made'] == 0
    assert revised['hit_points'] == 0
    assert next(p for p in revised['players'] if p['player_id'] == 3)['selling_price'] == 4.8
    tm.undo_last_action()
    assert tm.load_team()['transfers_made'] == 1
    assert tm.load_team()['hit_points'] == 4


def test_get_conn_enables_wal_busy_timeout_and_foreign_keys(isolated_db):
    with db.get_conn() as conn:
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    assert str(journal).lower() == "wal"
    assert int(busy) == 5000
    assert int(fk) == 1


def test_init_db_is_idempotent_under_concurrent_threads(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "concurrent.db")
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(db.init_db) for _ in range(16)]
        for fut in futures:
            fut.result()
    with db.get_conn() as conn:
        user = conn.execute("SELECT user_id FROM users WHERE user_id=?", (db.DEFAULT_USER_ID,)).fetchone()
    assert user is not None


class TestHardenedFplApiErrors:
    def test_timeout_raises_friendly_value_error(self):
        with patch("app.team_manager.requests.get", side_effect=requests.Timeout("timed out")):
            with pytest.raises(ValueError, match="timed out"):
                tm.fetch_squad_from_fpl(12345, gw=1)

    def test_connection_error_raises_friendly_value_error(self):
        with patch("app.team_manager.requests.get", side_effect=requests.ConnectionError("offline")):
            with pytest.raises(ValueError, match="Could not reach"):
                tm.fetch_squad_from_fpl(12345, gw=1)

    def test_http_error_raises_friendly_value_error(self):
        resp = Mock(status_code=500)
        resp.raise_for_status.side_effect = requests.HTTPError("server error")
        with patch("app.team_manager.requests.get", return_value=resp):
            with pytest.raises(ValueError, match="HTTP 500"):
                tm.fetch_squad_from_fpl(12345, gw=1)

    def test_none_bank_in_entry_history_defaults_to_zero(self):
        resp = Mock(status_code=200)
        resp.raise_for_status = Mock()
        resp.json.return_value = {
            "picks": [{"element": 1, "position": 1}],
            "entry_history": {"bank": None},
            "active_chip": None,
        }
        with patch("app.team_manager.requests.get", return_value=resp):
            data = tm.fetch_squad_from_fpl(12345, gw=1)
        assert data["bank"] == 0.0

    def test_live_event_context_handles_request_exception_and_bad_json(self):
        with patch("app.team_manager.requests.get", side_effect=requests.ConnectionError("down")):
            with pytest.raises(ValueError, match="Could not reach"):
                tm._live_event_context()
        resp = Mock(status_code=200)
        resp.raise_for_status = Mock()
        resp.json.side_effect = ValueError("bad json")
        with patch("app.team_manager.requests.get", return_value=resp):
            with pytest.raises(ValueError, match="Could not verify"):
                tm._live_event_context()


def test_configure_plan_after_aba_round_trip_clears_transfer_history_without_stopiteration(squad):
    # A -> B -> A round-trip leaves transfers_made == 0 with B still inside history snapshots.
    tm.apply_transfer(3, 16, 5.0)
    round_trip = tm.apply_transfer(16, 3, 5.0)
    assert round_trip["transfers_made"] == 0
    assert round_trip["history_count"] == 2

    prices = {p["player_id"]: 4.9 for p in round_trip["players"]}
    updated = tm.configure_plan(1.5, 2, prices)
    assert updated["bank"] == 1.5
    assert updated["free_transfers"] == 2
    assert updated["history_count"] == 0
    assert all(p["selling_price"] == 4.9 for p in updated["players"])


def test_configure_plan_normalizes_baseline_selling_prices_to_float(squad):
    raw_prices = {
        p["player_id"]: ("4.8" if p["player_id"] == 3 else Decimal("4.9") if p["player_id"] == 4 else 5)
        for p in squad["players"]
    }
    state = tm.configure_plan("1.2", 2, raw_prices)
    assert state["bank"] == 1.2
    for p in state["baseline"]["players"]:
        assert type(p["selling_price"]) is float
    assert next(p["selling_price"] for p in state["baseline"]["players"] if p["player_id"] == 3) == 4.8
    assert next(p["selling_price"] for p in state["baseline"]["players"] if p["player_id"] == 4) == 4.9


def test_configure_plan_default_wildcard_does_not_leak_transient_wildcard_into_baseline(squad):
    assert squad["baseline"]["wildcard"] is False
    tm.set_wildcard(True)
    prices = {p["player_id"]: 5.0 for p in squad["players"]}
    configured = tm.configure_plan(1.0, 2, prices)
    assert configured["wildcard"] is True
    assert configured["baseline"]["wildcard"] is False

    restored = tm.restore_original_squad()
    assert restored["wildcard"] is False
    assert restored["bank"] == 1.0


def test_restore_original_squad_recovers_from_price_drop_deadlock(squad, catalog):
    # Make a transfer, then simulate a market price fall on an owned baseline player.
    tm.apply_transfer(3, 16, 5.0)
    catalog[4]["now_cost"] = 4.8
    catalog[3]["now_cost"] = 4.7

    broken = tm.load_team()
    assert any("Saved selling prices exceed" in e for e in broken["validation_errors"])
    with pytest.raises(ValueError, match="Restore"):
        tm.configure_plan(2.0, 1, {p["player_id"]: 4.5 for p in broken["players"]})

    # Restore must break the Catch-22 by clamping dropped prices and unconfirming finances.
    restored = tm.restore_original_squad()
    assert restored["validation_errors"] == []
    assert restored["transfers_made"] == 0
    assert restored["finances_confirmed"] is False
    by_pid = {p["player_id"]: p["selling_price"] for p in restored["players"]}
    assert by_pid[3] == 4.7
    assert by_pid[4] == 4.8

    # User can immediately reconfirm exact selling prices and resume transferring.
    reconfirmed = tm.configure_plan(2.0, 1, by_pid)
    assert reconfirmed["finances_confirmed"] is True
    assert tm.apply_transfer(3, 16, 5.0)["transfers_made"] == 1


def test_import_allowed_when_live_gw_ahead_of_local_predictions_marks_stale(squad, monkeypatch):
    # Local predictions are GW 6, but live FPL deadline passed so live is now GW 7 (same season).
    public = [
        {
            "element": p["player_id"],
            "position": 11 + p["bench_order"] if p["bench_order"] else i,
            "is_captain": p["is_captain"],
            "is_vice_captain": p["is_vice_captain"],
        }
        for i, p in enumerate(sorted(squad["players"], key=lambda p: p["bench_order"] or 0), 1)
    ]
    monkeypatch.setattr(tm, "_live_event_context", lambda: ("2026-27", 7, "2099-01-01T00:00:00Z"))
    fetch = Mock(return_value={"picks": public, "bank": 0.5, "active_chip": None})
    monkeypatch.setattr(tm, "fetch_squad_from_fpl", fetch)

    imported = tm.import_team_from_fpl(1234, free_transfers=1)
    fetch.assert_called_once_with(1234, 6)
    assert imported["imported_gw"] == 6
    assert imported["plan_gw"] == 7
    assert imported["validation_errors"] == []
    assert imported["predictions_stale"] is True
    assert imported["prediction_gw"] == 6


def test_unused_get_replacement_suggestions_removed():
    assert not hasattr(tm, "get_replacement_suggestions")
