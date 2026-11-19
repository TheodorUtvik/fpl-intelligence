"""Optimizer page and unified pitch component contracts."""

import importlib
from unittest.mock import Mock

import dash
import pandas as pd
import pytest

from app.components.pitch import build_bench, build_pitch, row_xs_pct


@pytest.fixture
def page(monkeypatch):
    # Load the page without app.app, which initializes the real team database.
    monkeypatch.setattr(dash, "register_page", lambda *args, **kwargs: None)
    monkeypatch.setattr("app.data_loader.get_latest_gw", lambda: 5)
    return importlib.import_module("app.pages.optimizer")


def _walk(component):
    yield component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None:
            yield from _walk(child)


def _squad():
    positions = [
        "GKP", *["DEF"] * 4, *["MID"] * 4, *["FWD"] * 2,
        "GKP", "DEF", "MID", "FWD",
    ]
    return pd.DataFrame({
        "player_id": range(15),
        "position": positions,
        # Same display name must never identify captain/vice-captain.
        "web_name": ["Same name"] * 15,
        "team_name": ["Arsenal"] * 15,
        "now_cost": [5.0] * 15,
        "predicted_pts": [4.0] * 11 + [8.0] * 4,
        "is_starter": [True] * 11 + [False] * 4,
        "is_captain": [True] + [False] * 14,
        "is_vice_captain": [False, True] + [False] * 13,
        "bench_order": [None] * 11 + [1, 3, 4, 2],
    })


def test_layout_is_dynamic_and_guards_cold_start(page, monkeypatch):
    assert callable(page.layout)

    # Cold-start: renders warming up alert
    monkeypatch.setattr(page, "predictions_available", lambda: False)
    cold = page.layout()
    cold_texts = [c for c in _walk(cold) if isinstance(c, str)]
    assert any("not ready yet" in t or "warming up" in t for t in cold_texts)

    # Warm state: renders budget slider, chip selector, lock/exclude dropdowns, calm empty state
    monkeypatch.setattr(page, "predictions_available", lambda: True)
    monkeypatch.setattr(page, "get_latest_gw", lambda: 5)
    monkeypatch.setattr(page, "get_available_players", lambda: _squad())
    warm = page.layout()
    nodes = list(_walk(warm))
    ids = {getattr(n, "id", None) for n in nodes}
    assert {"opt-squad-type", "opt-budget", "opt-locked", "opt-excluded", "opt-run-btn", "opt-results"}.issubset(ids)
    # Zero em-dashes in visible copy
    texts = [c for c in nodes if isinstance(c, str)]
    assert not any("—" in t for t in texts)
    assert any("Ready to solve" in t for t in texts)
    # Budget slider range 70..105 default 100.0
    slider = next(n for n in nodes if getattr(n, "id", None) == "opt-budget")
    assert slider.min == 70.0 and slider.max == 105.0 and slider.value == 100.0 and slider.step == 0.5


def test_full_squad_pitch_has_eleven_players_and_four_ordered_substitutes(page, monkeypatch):
    squad = _squad()
    optimizer = Mock()
    optimizer.select_squad.return_value = {
        "squad": squad, "status": "Optimal", "captain": "Same name",
        "vice_captain": "Same name", "total_cost": 75.0, "predicted_total": 48.0,
    }
    monkeypatch.setattr(page, "get_available_players", lambda: squad)
    monkeypatch.setattr(page, "get_optimizer", lambda: optimizer)
    output = page.run_optimizer(1, "squad")
    components = list(_walk(output))
    pitch = next(c for c in components if getattr(c, "className", "") == "pitch-wrap")
    players = [c for c in _walk(pitch) if getattr(c, "className", "") == "pitch-player enter"]
    assert len(players) == 11
    jerseys = [c for c in _walk(pitch) if getattr(c, "className", "").startswith("player-jersey")]
    assert sum(" captain" in c.className for c in jerseys) == 1
    assert sum(" vice" in c.className for c in jerseys) == 1
    bench = next(c for c in components if getattr(c, "className", "") == "bench-strip")
    assert len(bench.children) == 4
    assert [token.children[0].children for token in bench.children] == [
        "GK", "Bench 1", "Bench 2", "Bench 3",
    ]
    assert "Starting XI + captain" in [c for c in components if isinstance(c, str)]
    assert any("opt-grid" in (getattr(c, "className", "") or "") for c in components)
    assert any("table-scroll" in (getattr(c, "className", "") or "") for c in components)
    table = next(c for c in components if getattr(c, "className", "") == "data")
    assert len(table.children[1].children) == 15


def test_bench_boost_mode_and_budget_lock_exclude_forwarding(page, monkeypatch):
    squad = _squad()
    optimizer = Mock()
    optimizer.select_squad.return_value = {
        "squad": squad, "status": "Optimal", "captain": "Same name",
        "vice_captain": "Same name", "total_cost": 94.5, "predicted_total": 80.0,
        "chip_mode": "bench_boost",
    }
    monkeypatch.setattr(page, "get_available_players", lambda: squad)
    monkeypatch.setattr(page, "get_optimizer", lambda: optimizer)

    output = page.run_optimizer(1, "bench_boost", budget=95.0, locked_ids=[1, 2], excluded_ids=[14])
    optimizer.select_squad.assert_called_once_with(
        squad, budget=95.0, chip_mode="bench_boost", locked_ids=[1, 2], excluded_ids=[14]
    )
    texts = [c for c in _walk(output) if isinstance(c, str)]
    assert "All 15 + captain (BB)" in texts
    assert "Bench · all 15 score on Bench Boost" in texts


def test_value_error_from_solver_renders_fault_alert_instead_of_crashing(page, monkeypatch):
    squad = _squad()
    optimizer = Mock()
    optimizer.select_squad.side_effect = ValueError("A player cannot be both locked and excluded.")
    monkeypatch.setattr(page, "get_available_players", lambda: squad)
    monkeypatch.setattr(page, "get_optimizer", lambda: optimizer)

    output = page.run_optimizer(1, "squad", budget=100.0, locked_ids=[1], excluded_ids=[1])
    assert output.color == "danger"
    assert "both locked and excluded" in str(output.children)


def test_standalone_xi_has_no_bench(page, monkeypatch):
    xi = _squad().iloc[:11].copy()
    optimizer = Mock()
    optimizer.select_starting_xi.return_value = {
        "xi": xi, "status": "Optimal", "captain": "Same name",
        "vice_captain": "Same name", "total_cost": 55.0,
        "predicted_total": 48.0, "formation": "4-4-2",
    }
    monkeypatch.setattr(page, "get_available_players", lambda: xi)
    monkeypatch.setattr(page, "get_optimizer", lambda: optimizer)
    output = page.run_optimizer(1, "xi", budget=85.0, locked_ids=[0], excluded_ids=[5])
    optimizer.select_starting_xi.assert_called_once_with(
        xi, budget=85.0, locked_ids=[0], excluded_ids=[5]
    )
    assert not any(getattr(c, "className", "") == "bench-strip" for c in _walk(output))


def test_initial_appearance_does_not_run_solver(page, monkeypatch):
    loader = Mock()
    monkeypatch.setattr(page, "get_available_players", loader)
    assert page.run_optimizer(0, "squad") is dash.no_update
    loader.assert_not_called()


def test_unified_pitch_component_margins_truncation_and_accessibility():
    assert row_xs_pct(1) == [50.0]
    assert row_xs_pct(5) == [8.0, 29.0, 50.0, 71.0, 92.0]

    starters = [
        {"player_id": 1, "web_name": "Alexander-Arnold", "position": "DEF", "team_name": "LIV", "predicted_pts": 6.4, "is_captain": True, "status": "d"},
    ]
    pitch = build_pitch(
        starters, interactive=True, selected_pid=1, animate_entrance=False, highlight_pids={1}
    )
    btn = next(c for c in _walk(pitch) if getattr(c, "role", None) == "button")
    assert btn.tabIndex == "0"
    assert "mt-player" in btn.className
    assert "mt-selected" in btn.className
    assert "is-new" in btn.className
    assert "mt-status-warn" in btn.className
    assert "enter" not in btn.className
    assert btn.style.get("opacity") == "1"
    assert btn.children[1].children == "Alexander-."
    assert "Alexander-Arnold" in getattr(btn, "aria-label", "") or "Alexander-Arnold" in btn._namespace

    bench = build_bench(
        [
            {"player_id": 2, "web_name": "VeryLongBenchName", "position": "GKP", "team_name": "ARS", "predicted_pts": 3.1, "bench_order": 1},
            {"player_id": 3, "web_name": "SubOutfield", "position": "MID", "team_name": "MCI", "predicted_pts": 4.2, "bench_order": 2},
        ],
        interactive=True,
    )
    bench_btns = [c for c in _walk(bench) if getattr(c, "role", None) == "button"]
    assert len(bench_btns) == 2
    assert bench_btns[0].children[0].children == "GK"
    assert bench_btns[0].children[2].children == "VeryLongBe."
    assert bench_btns[1].children[0].children == "Bench 1"
