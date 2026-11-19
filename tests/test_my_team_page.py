"""UI integration contracts: dynamic guards, ownership, budget gates, and Dash 4 stability."""
import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import dash
import pandas as pd
import pytest
from dash import dcc


@pytest.fixture
def page(monkeypatch):
    monkeypatch.setattr(dash, "register_page", lambda *a, **k: None)
    return importlib.import_module("app.pages.my_team")


def walk(c):
    yield c
    children = getattr(c, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None:
            yield from walk(child)


def _sample_pool_and_team():
    positions = ["GKP", *["DEF"] * 4, *["MID"] * 4, *["FWD"] * 2, "GKP", "DEF", "MID", "FWD"]
    rows = [
        {
            "player_id": i,
            "position": pos,
            "team": (i % 5) + 1,
            "web_name": f"Player{i}",
            "team_name": f"T{(i % 5) + 1}",
            "now_cost": 5.0,
            "predicted_pts": 4.0 + (i % 4),
            "status": "a",
            "prediction_available": True,
        }
        for i, pos in enumerate(positions, 1)
    ]
    rows.append({
        "player_id": 16,
        "position": "DEF",
        "team": 6,
        "web_name": "TargetDef",
        "team_name": "ARS",
        "now_cost": 5.2,
        "predicted_pts": 8.0,
        "status": "d",
        "prediction_available": True,
    })
    pool = pd.DataFrame(rows)
    players = [
        {
            "id": i,
            "player_id": i,
            "purchase_price": 5.0,
            "selling_price": 5.0,
            "bench_order": None if i <= 11 else i - 11,
            "is_captain": int(i == 6),
            "is_vice_captain": int(i == 7),
        }
        for i in range(1, 16)
    ]
    team = {
        "players": players,
        "baseline": {"players": [dict(p) for p in players], "bank": 1.0, "free_transfers": 1, "wildcard": False},
        "bank": 1.0,
        "free_transfers": 1,
        "initial_free_transfers": 1,
        "transfers_made": 0,
        "hit_points": 0,
        "wildcard": False,
        "finances_confirmed": True,
        "validation_errors": [],
        "revision": 3,
        "fpl_team_id": 12345,
        "season": "2026-27",
        "imported_gw": 5,
        "plan_gw": 6,
        "prediction_gw": 6,
        "predictions_stale": False,
        "history_count": 0,
        "gross_expected_pts": 60.0,
        "expected_pts": 60.0,
        "impact": 0.0,
    }
    return pool, team


def test_layout_has_demo_banner_no_hardcoded_id_no_interval_no_confirm_dialog(page):
    nodes = list(walk(page.layout))
    # Public demo disclosure banner is present
    texts = [n for n in nodes if isinstance(n, str)]
    assert any("Shared demo workspace" in t for t in texts)
    # Zero em-dashes in visible copy
    assert not any("—" in t for t in texts)
    # No hardcoded personal team ID 888630
    team_id_input = next(n for n in nodes if getattr(n, "id", None) == "mt-team-id")
    assert team_id_input.value is None
    assert team_id_input.placeholder == "e.g. 123456"
    # Zero dcc.Interval polling and zero native dcc.ConfirmDialog
    assert not any(isinstance(n, dcc.Interval) for n in nodes)
    assert not any(isinstance(n, dcc.ConfirmDialog) for n in nodes)
    # Search uses live debounce=0.2
    search_input = next(n for n in nodes if getattr(n, "id", None) == "mt-player-search")
    assert search_input.debounce == 0.2


def test_dynamic_zero_click_never_mutates_even_with_other_clicked_button(page, monkeypatch):
    trigger = {"type": "mt-action", "action": "wildcard", "index": 0}
    monkeypatch.setattr(
        dash,
        "ctx",
        SimpleNamespace(
            triggered_id=trigger,
            inputs_list=[
                {},
                [
                    {"id": trigger, "value": 0},
                    {"id": {"type": "mt-action", "action": "undo", "index": 0}, "value": 1},
                ],
                [],
            ],
        ),
    )
    load = Mock()
    monkeypatch.setattr(page.tm, "load_team", load)
    result = page.mutate_team(0, [0, 1], [], None, 1, None, None, 1, 0, [], [], [], [], [], [])
    assert result == (dash.no_update, dash.no_update)
    load.assert_not_called()


def test_replacement_search_includes_unforecasted_and_uses_full_club_ownership(page, monkeypatch):
    pool = pd.DataFrame([
        {"player_id": 1, "position": "DEF", "team": 1, "web_name": "Owned", "team_name": "A", "now_cost": 5.0, "predicted_pts": 4.0, "status": "i"},
        {"player_id": 2, "position": "MID", "team": 2, "web_name": "Flagged owned", "team_name": "B", "now_cost": 5.0, "predicted_pts": 0.0, "status": "i"},
        {"player_id": 3, "position": "MID", "team": 2, "web_name": "Owned2", "team_name": "B", "now_cost": 5.0, "predicted_pts": 2.0, "status": "a"},
        {"player_id": 4, "position": "MID", "team": 2, "web_name": "Owned3", "team_name": "B", "now_cost": 5.0, "predicted_pts": 2.0, "status": "a"},
        {"player_id": 900, "position": "DEF", "team": 2, "web_name": "Illegal fourth", "team_name": "B", "now_cost": 4.0, "predicted_pts": 20.0, "status": "a"},
        {"player_id": 901, "position": "DEF", "team": 3, "web_name": "New signing", "team_name": "C", "now_cost": 6.0, "predicted_pts": 0.0, "prediction_available": False, "status": "a"},
        {"player_id": 902, "position": "DEF", "team": 3, "web_name": "Flagged", "team_name": "C", "now_cost": 4.0, "predicted_pts": 10.0, "status": "d"},
    ])
    monkeypatch.setattr(page, "get_players_with_predictions", lambda: pool)
    picks = [
        {"player_id": pid, "bench_order": None, "is_captain": pid == 1, "is_vice_captain": pid == 2, "selling_price": 4.5}
        for pid in range(1, 5)
    ]
    team = {"players": picks, "bank": 0.5, "wildcard": False, "free_transfers": 0}
    selected = page._enrich(team)[0]
    candidates = page._replacement_candidates(team, selected)
    assert [p["player_id"] for p in candidates] == [901]
    assert candidates[0]["affordable"] is False
    assert candidates[0]["cost_delta"] == 1.5
    assert candidates[0]["pts_delta"] == -12
    selected["bench_order"] = 2
    team["wildcard"] = True
    assert page._replacement_candidates(team, selected, "New")[0]["pts_delta"] == 0
    assert page._replacement_candidates(team, selected, "Flagged", True)[0]["player_id"] == 902


def test_replacement_candidates_prioritize_affordable_before_top_30_slice(page, monkeypatch):
    rows = [
        {"player_id": 1, "position": "MID", "team": 1, "web_name": "OwnedMid", "team_name": "A", "now_cost": 5.0, "predicted_pts": 3.0, "status": "a"},
    ]
    # 35 expensive over-budget players with higher predicted_pts than the 1 affordable option.
    for pid in range(100, 135):
        rows.append({
            "player_id": pid, "position": "MID", "team": 2, "web_name": f"Expensive{pid}",
            "team_name": "B", "now_cost": 12.0, "predicted_pts": 15.0, "status": "a",
        })
    rows.append({
        "player_id": 200, "position": "MID", "team": 3, "web_name": "AffordableGem",
        "team_name": "C", "now_cost": 5.0, "predicted_pts": 5.0, "status": "a",
    })
    monkeypatch.setattr(page, "get_players_with_predictions", lambda: pd.DataFrame(rows))
    team = {
        "players": [{"player_id": 1, "bench_order": None, "is_captain": False, "is_vice_captain": False, "selling_price": 5.0}],
        "bank": 0.0,
        "wildcard": True,
        "free_transfers": 1,
    }
    selected = page._enrich(team)[0]
    candidates = page._replacement_candidates(team, selected, limit=30)
    assert len(candidates) == 30
    assert candidates[0]["player_id"] == 200
    assert candidates[0]["affordable"] is True


def test_finance_confirmation_error_preserves_mt_refresh_as_no_update(page, monkeypatch):
    trigger = {"type": "mt-action", "action": "finance", "index": 0}
    monkeypatch.setattr(
        dash,
        "ctx",
        SimpleNamespace(triggered_id=trigger, inputs_list=[{}, [{"id": trigger, "value": 1}], []]),
    )
    monkeypatch.setattr(page.tm, "load_team", lambda: {"wildcard": True})
    configure = Mock()
    monkeypatch.setattr(page.tm, "configure_plan", configure)
    result = page.mutate_team(
        0,
        [1],
        [],
        None,
        1,
        None,
        None,
        1,
        0,
        [{"field": "bank"}, {"field": "ft"}, {"field": "checked"}],
        [0.4, 1, []],
        [],
        [],
        [],
        [],
    )
    assert result[0] is dash.no_update
    assert result[1].color == "danger"
    assert "tick the confirmation box" in str(result[1].children)
    assert "mt-toast" in (result[1].className or "")
    configure.assert_not_called()


def test_finance_save_omits_wildcard_to_preserve_baseline(page, monkeypatch):
    trigger = {"type": "mt-action", "action": "finance", "index": 0}
    monkeypatch.setattr(
        dash,
        "ctx",
        SimpleNamespace(triggered_id=trigger, inputs_list=[{}, [{"id": trigger, "value": 1}], []]),
    )
    monkeypatch.setattr(page.tm, "load_team", lambda: {"wildcard": True})
    configure = Mock()
    monkeypatch.setattr(page.tm, "configure_plan", configure)
    result = page.mutate_team(
        0,
        [1],
        [],
        None,
        1,
        None,
        None,
        5,
        0,
        [{"field": "bank"}, {"field": "ft"}, {"field": "checked"}],
        [0.4, 2, ["yes"]],
        [{"index": 1}],
        [5.0],
        [],
        [],
    )
    assert result[0] == 1
    # Must NOT pass transient wildcard positionally or by keyword.
    configure.assert_called_once_with(0.4, 2, {1: 5.0}, expected_revision=5)


def test_mutate_team_guards_none_team_cleanly(page, monkeypatch):
    trigger = {"type": "mt-action", "action": "wildcard", "index": 0}
    monkeypatch.setattr(
        dash,
        "ctx",
        SimpleNamespace(triggered_id=trigger, inputs_list=[{}, [{"id": trigger, "value": 1}], []]),
    )
    monkeypatch.setattr(page.tm, "load_team", lambda: None)
    refresh, alert = page.mutate_team(0, [1], [], None, 1, None, None, 1, 0, [], [], [], [], [], [])
    assert refresh is dash.no_update
    assert alert.color == "danger"
    assert "Import a team" in str(alert.children)


def test_transfer_advice_passes_bank_and_ft_by_name_and_handles_empty_positive_gain(page, monkeypatch):
    positions = ["GKP", *["DEF"] * 4, *["MID"] * 4, *["FWD"] * 2, "GKP", "DEF", "MID", "FWD"]
    players = [
        {"player_id": i, "bench_order": None if i < 11 else i - 10, "is_captain": i == 0, "is_vice_captain": i == 1, "selling_price": 5.0}
        for i in range(15)
    ]
    monkeypatch.setattr(
        page.tm,
        "load_team",
        lambda: {"players": players, "validation_errors": [], "finances_confirmed": True, "bank": 0.4, "free_transfers": 1, "wildcard": False},
    )
    monkeypatch.setattr(page, "get_players_with_predictions", lambda: pd.DataFrame({"player_id": range(15), "position": positions}))
    optimizer = Mock()
    optimizer.recommend_transfers.return_value = [{"transfers_out": ["A"], "transfers_in": ["B"], "gross_gain": 1.0, "hit": 4, "net_gain": -3.0, "cost_change": 0.0}]
    monkeypatch.setattr(page, "get_optimizer", lambda: optimizer)

    output = page.render_transfers(True, 0)
    assert optimizer.recommend_transfers.call_args.kwargs["bank"] == 0.4
    assert optimizer.recommend_transfers.call_args.kwargs["free_transfers"] == 1
    assert "Rolling a free transfer" in output.children


def test_toggle_transfers_updates_button_label(page):
    assert page.toggle_transfers(0, False) == (dash.no_update, dash.no_update)
    assert page.toggle_transfers(1, False) == (True, "Hide recommendations")
    assert page.toggle_transfers(2, True) == (False, "Best transfers")


def test_invalid_legacy_squad_requires_import_without_false_metrics(page, monkeypatch):
    monkeypatch.setattr(page.tm, "load_team", lambda: {"validation_errors": ["Previous season"], "revision": 2})
    notice, kpis, controls, pitch, revision, opened, prev_squad, ws_style = page.render_pitch(0)
    assert "Previous season" in notice.children
    assert kpis == controls == pitch == []
    assert revision == 2 and opened is True
    assert prev_squad is None
    assert ws_style == {"display": "none"}


def test_render_pitch_skips_cascade_on_edits_and_highlights_new_player(page, monkeypatch):
    pool, team = _sample_pool_and_team()
    monkeypatch.setattr(page, "get_players_with_predictions", lambda: pool)
    monkeypatch.setattr(page.tm, "load_team", lambda: team)

    # Initial mount plays entrance animation
    _, _, _, pitch1, _, _, prev1, ws1 = page.render_pitch(0, prev_squad=None)
    assert ws1 == {"display": "block"}
    tokens1 = [c for c in walk(pitch1[0]) if "pitch-player" in (getattr(c, "className", "") or "")]
    assert len(tokens1) == 11
    assert all("enter" in t.className for t in tokens1)

    # Subsequent transfer of player 2 -> 16 skips cascade and highlights only player 16 with .is-new
    team["players"][1]["player_id"] = 16
    _, _, _, pitch2, _, _, prev2, _ = page.render_pitch(1, prev_squad=prev1)
    tokens2 = [c for c in walk(pitch2[0]) if "pitch-player" in (getattr(c, "className", "") or "")]
    assert not any("enter" in t.className for t in tokens2)
    new_tokens = [t for t in tokens2 if "is-new" in t.className]
    assert len(new_tokens) == 1
    assert new_tokens[0].id == {"type": "mt-token", "index": 16}
    assert 16 in prev2["pids"]


def test_render_pitch_keeps_recovery_controls_on_price_drop_and_allows_viewing_after_deadline(page, monkeypatch):
    pool, team = _sample_pool_and_team()
    monkeypatch.setattr(page, "get_players_with_predictions", lambda: pool)

    # Price drop keeps Revert plan and finance controls accessible
    team["validation_errors"] = ["Saved selling prices exceed current market prices. Restore and reconfirm finances or reimport."]
    monkeypatch.setattr(page.tm, "load_team", lambda: team)
    notice, kpis, controls, pitch, _, opened, _, ws_style = page.render_pitch(0)
    assert "Market prices fell" in notice.children
    assert len(kpis) == 4
    assert len(pitch) == 2
    assert opened is False
    assert ws_style == {"display": "block"}
    control_nodes = list(walk(controls))
    assert any(getattr(n, "id", None) == {"type": "mt-action", "action": "restore", "index": 0} for n in control_nodes)
    assert any("mt-finances" in (getattr(n, "className", "") or "") for n in control_nodes)

    # Deadline passed still allows viewing the squad and opens import drawer
    team["validation_errors"] = ["This plan's gameweek deadline has passed. Reimport your live FPL team to continue planning."]
    notice2, kpis2, _, pitch2, _, opened2, _, ws_style2 = page.render_pitch(1)
    assert "deadline has passed" in notice2.children
    assert len(kpis2) == 4
    assert len(pitch2) == 2
    assert opened2 is True
    assert ws_style2 == {"display": "block"}


def test_render_panel_shows_status_pills_and_inline_confirm_bar(page, monkeypatch):
    pool, team = _sample_pool_and_team()
    monkeypatch.setattr(page, "get_players_with_predictions", lambda: pool)
    monkeypatch.setattr(page.tm, "load_team", lambda: team)
    monkeypatch.setattr(page, "_get_team_horizons", lambda: ({}, None))

    pending = {
        "out": 2,
        "in": 16,
        "out_name": "Player2",
        "in_name": "TargetDef",
        "out_sale": 5.0,
        "cost": 5.2,
        "bank_after": 0.8,
        "hit": 0,
        "revision": 3,
    }
    panel = page.render_panel(2, 0, "", ["yes"], pending=pending)
    nodes = list(walk(panel))
    # Human-readable Doubtful status pill (never raw "ARS · d" or "· a")
    pills = [n for n in nodes if "status-pill" in (getattr(n, "className", "") or "")]
    assert any(p.children == "Doubtful" and "status-d" in p.className for p in pills)
    assert not any(isinstance(n, str) and "· a" in n for n in nodes)
    # Inline editorial confirm bar with Confirm & Cancel buttons
    assert any("mt-confirm-bar" in (getattr(n, "className", "") or "") for n in nodes)
    assert any(getattr(n, "id", None) == {"type": "mt-confirm-xfer", "index": 16} for n in nodes)
    assert any(getattr(n, "id", None) == {"type": "mt-cancel-xfer", "index": 16} for n in nodes)


def test_update_selected_ignores_noop_reclick(page, monkeypatch):
    monkeypatch.setattr(dash, "ctx", SimpleNamespace(triggered_id="mt-click-relay"))
    assert page.update_selected({"pid": 7, "ts": 100}, None, 0, current_selected=None) == 7
    assert page.update_selected({"pid": 7, "ts": 200}, None, 0, current_selected=7) is dash.no_update
    assert page.update_selected({"pid": 8, "ts": 300}, None, 0, current_selected=7) == 8

    monkeypatch.setattr(dash, "ctx", SimpleNamespace(triggered_id="mt-close-relay"))
    assert page.update_selected(None, {"ts": 400}, 0, current_selected=8) is None
    assert page.update_selected(None, {"ts": 500}, 0, current_selected=None) is dash.no_update


def test_enrich_guards_missing_player_ids_safely(page, monkeypatch):
    monkeypatch.setattr(page, "get_players_with_predictions", lambda: pd.DataFrame())
    team = {"players": [{"player_id": 999, "selling_price": 4.5, "bench_order": None, "is_captain": 0, "is_vice_captain": 0}]}
    enriched = page._enrich(team)
    assert len(enriched) == 1
    assert enriched[0]["web_name"] == "Player #999"
    assert enriched[0]["now_cost"] == 4.5
    assert page._enrich(None) == []


def test_stage_transfer_and_cancel_inline_confirm_bar(page, monkeypatch):
    pool, team = _sample_pool_and_team()
    monkeypatch.setattr(page, "get_players_with_predictions", lambda: pool)
    monkeypatch.setattr(page.tm, "load_team", lambda: team)

    # Staging a transfer returns structured pending dict with Out/In/bank_after/hit
    apply_trigger = {"type": "mt-apply-btn", "index": 16}
    monkeypatch.setattr(
        dash,
        "ctx",
        SimpleNamespace(
            triggered_id=apply_trigger,
            inputs_list=[[{"id": apply_trigger, "value": 1}], [], {}, {}],
        ),
    )
    pending, msg = page.stage_transfer([1], [], 2, 0, 3)
    assert msg == ""
    assert pending["out"] == 2
    assert pending["in"] == 16
    assert pending["out_name"] == "Player2"
    assert pending["in_name"] == "TargetDef"
    assert pending["bank_after"] == 0.8
    assert pending["hit"] == 0

    # Zero-click mount of Cancel button must NOT clear pending transfer
    cancel_trigger = {"type": "mt-cancel-xfer", "index": 16}
    monkeypatch.setattr(
        dash,
        "ctx",
        SimpleNamespace(
            triggered_id=cancel_trigger,
            inputs_list=[[], [{"id": cancel_trigger, "value": 0}], {}, {}],
        ),
    )
    assert page.stage_transfer([], [0], 2, 0, 3) == (dash.no_update, dash.no_update)

    # Clicking Cancel clears pending transfer cleanly
    monkeypatch.setattr(
        dash,
        "ctx",
        SimpleNamespace(
            triggered_id=cancel_trigger,
            inputs_list=[[], [{"id": cancel_trigger, "value": 1}], {}, {}],
        ),
    )
    assert page.stage_transfer([], [1], 2, 0, 3) == (None, "")
