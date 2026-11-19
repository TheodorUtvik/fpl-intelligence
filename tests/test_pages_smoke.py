"""
Smoke & contract tests for app core routing and analysis pages:
  - Dash path_template matches /player/<id>
  - app.py zero-FOUC head script, sticky <header id='topbar'>, breadcrumbs
  - player.py SHAP Extraction with shap.Explanation, DGW form chart, cold-start safety
  - results.py completed-GW default tab, frozen snapshot (no in-sample leakage),
    DGW aggregation, Spearman + Top-15 / Captaincy baseline metrics, cross-season links
  - home.py & top50.py cold-start guards, injured filtering, search, saved snapshot selection
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import shap
from dash import dcc, html


def _walk(component):
    yield component
    children = getattr(component, "children", None)
    for child in (children if isinstance(children, (list, tuple)) else [children]):
        if child is not None:
            yield from _walk(child)


def _texts(component) -> list[str]:
    return [c for c in _walk(component) if isinstance(c, str)]


# ── Routing & App Shell ──────────────────────────────────────────────────────

def test_player_route_path_template_matches_player_id():
    from dash._pages import _path_to_page  # noqa: PLC0415

    import app.app  # noqa: F401, PLC0415

    page, path_vars = _path_to_page("player/1")
    assert page is not None
    assert page["module"].endswith("pages.player")
    assert page["path_template"] == "/player/<player_id>"
    assert path_vars == {"player_id": "1"}


def test_app_shell_zero_fouc_sticky_topbar_and_spa_links():
    import app.app as main_app  # noqa: PLC0415

    assert "localStorage.getItem('fpl-theme')" in main_app.app.index_string
    assert "fonts.googleapis.com" in main_app.app.index_string

    nodes = list(_walk(main_app.app.layout))
    # Sticky topbar is a direct <header id="topbar" class="topbar"> with mobile theme toggle
    topbar = next(n for n in nodes if getattr(n, "id", None) == "topbar")
    assert isinstance(topbar, html.Header)
    assert "topbar" in (getattr(topbar, "className", "") or "")
    assert any(getattr(n, "id", None) == "mobile-theme-toggle" for n in _walk(topbar))

    # No redundant dcc.Location(id="url") and no legacy html.A links in sidebar
    assert not any(getattr(n, "id", None) == "url" for n in nodes)
    assert not any(isinstance(n, html.A) for n in nodes)

    # All five sidebar nav items are dcc.Link components with kbd hints
    nav_ids = {"nav-home", "nav-top50", "nav-optimizer", "nav-my-team", "nav-results"}
    nav_links = [n for n in nodes if getattr(n, "id", None) in nav_ids]
    assert {n.id for n in nav_links} == nav_ids
    assert all(isinstance(n, dcc.Link) for n in nav_links)

    # Breadcrumbs handle /player/<id> and unknown routes cleanly
    assert main_app._resolve_breadcrumb("/unknown-route") == (None, "Not found")
    sec, _ = main_app._resolve_breadcrumb("/player/999999")
    assert sec == "Analysis"


# ── Player Page ──────────────────────────────────────────────────────────────

def test_player_shap_extraction_handles_shap_explanation_object():
    player = importlib.import_module("app.pages.player")

    feature_cols = ["rolling_pts_3gw", "rolling_xg_3gw", "fdr_next"]
    explanation = shap.Explanation(
        values=np.array([[1.25, 0.85, -0.40]], dtype=float),
        base_values=np.array([2.0], dtype=float),
        data=np.array([[6.0, 0.7, 4.0]], dtype=float),
        feature_names=feature_cols,
    )

    predictor = SimpleNamespace(
        feature_cols=feature_cols,
        explain=lambda X: explanation,
    )
    row = pd.Series({"rolling_pts_3gw": 6.0, "rolling_xg_3gw": 0.7, "fdr_next": 4.0})

    cols, vals = player._extract_shap_values(row, predictor)
    assert cols == feature_cols
    assert isinstance(vals, np.ndarray)
    assert vals.shape == (3,)
    assert np.allclose(vals, [1.25, 0.85, -0.40])

    fig = player._shap_chart(cols, vals)
    assert len(fig.data) == 1
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig.layout.plot_bgcolor == "rgba(0,0,0,0)"


def test_player_layout_cold_start_empty_features_no_keyerror(monkeypatch):
    player = importlib.import_module("app.pages.player")

    pool = pd.DataFrame([
        {
            "player_id": 1, "web_name": "Saka", "position": "MID", "team": 1,
            "team_name": "ARS", "status": "a", "now_cost": 10.0,
            "predicted_pts": 0.0, "pts_per_million": 0.0, "ownership_pct": 25.0,
            "prediction_available": False,
        }
    ])
    monkeypatch.setattr(player, "get_players_with_predictions", lambda: pool)
    monkeypatch.setattr(player, "load_features", lambda: pd.DataFrame())
    monkeypatch.setattr(player, "load_fpl_gameweeks", lambda: pd.DataFrame())
    monkeypatch.setattr(player, "load_fpl_players", lambda: pd.DataFrame())
    monkeypatch.setattr(player, "get_predictor", lambda: None)
    monkeypatch.setattr(player, "get_latest_gw", lambda: 0)
    monkeypatch.setattr(player, "get_predict_gw", lambda: 0)
    monkeypatch.setattr(player, "predictions_available", lambda: False)
    monkeypatch.setattr(player, "get_team_horizon", lambda n_gws=3: {})

    out = player.layout(player_id="1")
    all_text = " ".join(_texts(out))
    assert "Saka" in all_text
    assert "No feature history" in all_text

    # Empty pool falls back cleanly to warming_up_alert
    monkeypatch.setattr(player, "get_players_with_predictions", lambda: pd.DataFrame())
    cold = player.layout(player_id="1")
    assert "warming up" in " ".join(_texts(cold)).lower()

    # Invalid player_id handled cleanly
    bad = player.layout(player_id="not-a-number")
    assert "Invalid player ID" in " ".join(_texts(bad))


def test_player_form_chart_uses_true_gw_actuals_with_dgw_sum():
    player = importlib.import_module("app.pages.player")

    gws = pd.DataFrame({
        "player_id":    [1, 1, 1, 1],
        "round":        [1, 2, 3, 3],  # DGW in round 3
        "total_points": [5, 2, 7, 8],
        "minutes":      [90, 90, 90, 90],
    })
    agg = player._aggregate_player_gameweeks(gws, 1)
    assert agg["round"].tolist() == [1, 2, 3]
    assert agg["total_points"].tolist() == [5, 2, 15]

    fig = player._form_chart(agg, pd.DataFrame(), predict_gw=4, predicted_pts=6.5, pred_available=True)
    bar = fig.data[0]
    assert list(bar.x) == [1, 2, 3]
    assert list(bar.y) == [5, 2, 15]


# ── Results Page ─────────────────────────────────────────────────────────────

def test_results_defaults_to_completed_gw_and_uses_frozen_snapshot(monkeypatch):
    results = importlib.import_module("app.pages.results")

    snap = pd.DataFrame({
        "player_id": [10, 20],
        "web_name": ["Salah", "Palmer"],
        "position": ["MID", "MID"],
        "team_name": ["LIV", "CHE"],
        "predicted_pts": [7.5, 6.0],
    })
    actuals = pd.DataFrame({
        # Player 10 has a DGW in GW5 (6 + 5 = 11 pts)
        "player_id":    [10, 10, 20],
        "round":        [5,  5,  5],
        "total_points": [6,  5,  2],
        "minutes":      [90, 90, 90],
    })

    load_snap = Mock(side_effect=lambda gw: snap.copy() if gw == 5 else (_ for _ in ()).throw(FileNotFoundError()))
    monkeypatch.setattr(results, "load_predictions_for_gw", load_snap)
    monkeypatch.setattr(results, "load_fpl_gameweeks", lambda: actuals)
    monkeypatch.setattr(results, "get_latest_gw", lambda: 5)
    monkeypatch.setattr(results, "get_calibration_season_options", lambda: [])

    # Verify _build_comparison sums DGW points and uses frozen snapshot
    df, err = results._build_comparison(5)
    assert err is None
    assert len(df) == 2
    salah = df[df["player_id"] == 10].iloc[0]
    assert salah["actual_pts"] == 11
    assert salah["diff"] == pytest.approx(3.5)

    # Missing snapshot reports honest message rather than in-sample fallback
    missing_df, missing_reason = results._build_comparison(4)
    assert missing_df.empty
    assert "No saved pre-GW snapshot" in (missing_reason or "")

    # Layout tabs only include completed GWs <= 5 and default active_tab to tab-5 (not tab-6!)
    out = results.layout()
    tabs = next(c for c in _walk(out) if getattr(c, "id", None) == "results-gw-tabs")
    assert tabs.active_tab == "tab-5"
    tab_ids = [t.tab_id for t in tabs.children]
    assert "tab-6" not in tab_ids
    assert tab_ids == ["tab-5", "tab-4", "tab-3", "tab-2"]


def test_results_cold_start_guard_and_calibration_metrics_and_archive_links(monkeypatch):
    results = importlib.import_module("app.pages.results")

    # Cold start with no archived seasons returns warming_up_alert
    monkeypatch.setattr(results, "get_latest_gw", lambda: 0)
    monkeypatch.setattr(results, "get_calibration_season_options", lambda: [])
    cold = results.layout()
    assert "warming up" in " ".join(_texts(cold)).lower()

    # Calibration metrics include Spearman rank + Top-15/Captaincy vs Form baseline
    cal_df = pd.DataFrame({
        "predict_gw":      [5, 5, 5, 6, 6, 6],
        "player_id":       [1, 2, 3, 1, 2, 3],
        "web_name":        ["A", "B", "C", "A", "B", "C"],
        "position":        ["MID", "FWD", "DEF", "MID", "FWD", "DEF"],
        "team_name":       ["ARS", "MCI", "LIV", "ARS", "MCI", "LIV"],
        "predicted_pts":   [8.0, 5.0, 2.0, 7.0, 4.0, 1.0],
        "rolling_pts_3gw": [3.0, 6.0, 2.0, 2.0, 5.0, 1.0],
        "actual_pts":      [10.0, 4.0, 2.0, 9.0, 3.0, 1.0],
        "diff":            [2.0, -1.0, 0.0, 2.0, -1.0, 0.0],
    })
    metrics = results._compute_calibration_metrics(cal_df)
    assert metrics["spearman_rho"] == pytest.approx(1.0)
    assert metrics["model_cap"] == pytest.approx(9.5)
    assert metrics["form_cap"] == pytest.approx(3.5)

    # Archived season worst-misses table must NOT contain /player/ dcc.Link
    arch_tbl = results._worst_misses_table(cal_df, season_key="2025-26")
    assert not any(isinstance(c, dcc.Link) for c in _walk(arch_tbl))

    # Current season worst-misses table DOES link via dcc.Link
    cur_tbl = results._worst_misses_table(cal_df, season_key="current")
    assert any(isinstance(c, dcc.Link) for c in _walk(cur_tbl))


# ── Home & Top 50 Pages ──────────────────────────────────────────────────────

def test_home_cold_start_and_filters_injured_players(monkeypatch):
    home = importlib.import_module("app.pages.home")

    monkeypatch.setattr(home, "predictions_available", lambda: False)
    cold = home.layout()
    assert "warming up" in " ".join(_texts(cold)).lower()

    pool = pd.DataFrame([
        {
            "player_id": 1, "web_name": "InjuredStar", "position": "FWD", "team": 1,
            "team_name": "MCI", "status": "i", "now_cost": 14.0,
            "predicted_pts": 12.0, "pts_per_million": 0.86, "rolling_pts_3gw": 8.0,
            "rolling_xg_3gw": 1.0, "prediction_available": True,
        },
        {
            "player_id": 2, "web_name": "FitPick", "position": "MID", "team": 2,
            "team_name": "ARS", "status": "a", "now_cost": 10.0,
            "predicted_pts": 7.5, "pts_per_million": 0.75, "rolling_pts_3gw": 6.0,
            "rolling_xg_3gw": 0.6, "prediction_available": True,
        },
    ])
    avail = pool[pool["status"] == "a"].copy()
    monkeypatch.setattr(home, "predictions_available", lambda: True)
    monkeypatch.setattr(home, "get_latest_gw", lambda: 5)
    monkeypatch.setattr(home, "get_predict_gw", lambda: 6)
    monkeypatch.setattr(home, "get_players_with_predictions", lambda: pool)
    monkeypatch.setattr(home, "get_available_players", lambda: avail)

    out = home.layout()
    all_text = " ".join(_texts(out))
    assert "FitPick" in all_text
    assert "InjuredStar" not in all_text
    assert not any(isinstance(c, html.A) for c in _walk(out))

    # Position avg chart handles missing GKP/DEF/FWD without NaN text labels
    fig = home._avg_pts_by_position(avail)
    assert all("nan" not in str(t).lower() for t in fig.data[0].text)


def test_top50_cold_start_saved_snapshot_search_and_status_pills(monkeypatch):
    top50 = importlib.import_module("app.pages.top50")

    # Cold start with no live predictions and no saved history
    monkeypatch.setattr(top50, "predictions_available", lambda: False)
    monkeypatch.setattr(top50, "get_prediction_history_gws", lambda: [])
    monkeypatch.setattr(top50, "get_predict_gw", lambda: 0)
    cold = top50.layout()
    assert "warming up" in " ".join(_texts(cold)).lower()

    # Saved snapshot is honored even when gw == predict_gw
    saved_df = pd.DataFrame([
        {
            "player_id": 1, "web_name": "Salah", "position": "MID", "team": 1,
            "team_name": "LIV", "status": "d", "now_cost": 12.5,
            "predicted_pts": 8.4, "pts_per_million": 0.67, "rolling_pts_3gw": 7.0,
            "rolling_xg_3gw": 0.8, "rolling_xa_3gw": 0.4, "ownership_pct": 45.0,
        },
        {
            "player_id": 2, "web_name": "Saka", "position": "MID", "team": 2,
            "team_name": "ARS", "status": "i", "now_cost": 10.0,
            "predicted_pts": 7.1, "pts_per_million": 0.71, "rolling_pts_3gw": 6.0,
            "rolling_xg_3gw": 0.5, "rolling_xa_3gw": 0.5, "ownership_pct": 30.0,
        },
    ])
    live_loader = Mock(side_effect=AssertionError("Should not load live when saved:6 selected"))
    monkeypatch.setattr(top50, "get_players_with_predictions", live_loader)
    monkeypatch.setattr(top50, "load_predictions_for_gw", lambda gw: saved_df.copy())
    monkeypatch.setattr(top50, "get_latest_gw", lambda: 5)
    monkeypatch.setattr(top50, "get_predict_gw", lambda: 6)
    monkeypatch.setattr(top50, "predictions_available", lambda: True)
    monkeypatch.setattr(top50, "get_prediction_history_gws", lambda: [6])
    monkeypatch.setattr(top50, "get_team_horizon", lambda n_gws=3, start_gw=None: {})

    # Dynamic layout includes both live:6 and saved:6 + top50-search input
    page = top50.layout()
    gw_sel = next(c for c in _walk(page) if getattr(c, "id", None) == "top50-gw-select")
    assert [o["value"] for o in gw_sel.options] == ["live:6", "saved:6"]
    assert any(getattr(c, "id", None) == "top50-search" for c in _walk(page))

    # Selecting saved:6 honors snapshot and renders Doubtful / Injured status pills
    tbl, subtitle, title = top50.update_table("saved:6", None, None, "")
    live_loader.assert_not_called()
    assert "saved snapshot" in subtitle
    texts = " ".join(_texts(tbl))
    assert "Salah" in texts and "Doubtful" in texts
    assert "Saka" in texts and "Injured" in texts

    # Search filters by player name or club
    tbl_s, _, _ = top50.update_table("saved:6", "ALL", "predicted_pts", "ars")
    s_texts = " ".join(_texts(tbl_s))
    assert "Saka" in s_texts
    assert "Salah" not in s_texts

    # None selected_gw guarded cleanly
    none_tbl, _, _ = top50.update_table(None, None, None, None)
    assert "Select a gameweek" in " ".join(_texts(none_tbl))
