"""Unit tests for editorial analytics UX helpers (SHAP summary & fixture horizon)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from dash import html

from app.components.fixture_horizon import compute_team_horizon, render_fixture_pills
from app.components.shap_summary import (
    FEATURE_BUCKETS,
    FEATURE_LABELS,
    bucket_for_feature,
    build_shap_insights,
    humanize_feature,
)

ROOT = Path(__file__).resolve().parents[1]
HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")


def _walk_components(node):
    """Yield every Dash component in a tree."""
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk_components(item)
        return
    yield node
    children = getattr(node, "children", None)
    if children is not None:
        yield from _walk_components(children)


def _extract_text(node) -> str:
    """Concatenate all visible text strings inside a Dash component tree."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, (int, float)):
        return str(node)
    if isinstance(node, (list, tuple)):
        return "".join(_extract_text(item) for item in node)
    return _extract_text(getattr(node, "children", None))


def _assert_editorial_clean(tree) -> None:
    """Assert zero em-dashes in visible copy/titles and zero inline hex colors."""
    full_text = _extract_text(tree)
    assert "—" not in full_text, f"Unexpected em-dash in text: {full_text!r}"
    for comp in _walk_components(tree):
        title = getattr(comp, "title", None)
        if isinstance(title, str):
            assert "—" not in title, f"Unexpected em-dash in title: {title!r}"
        style = getattr(comp, "style", None)
        if isinstance(style, dict):
            for k, v in style.items():
                assert not HEX_COLOR_RE.search(str(v)), f"Inline hex color found in style[{k!r}]={v!r}"


# ── SHAP summary helpers ─────────────────────────────────────────────────────


def test_feature_labels_cover_all_model_and_new_features():
    model_cols = json.loads((ROOT / "models" / "feature_cols.json").read_text())
    expected_new = [
        "n_fixtures_next",
        "rolling_bps_3gw",
        "rolling_saves_3gw",
        "rolling_starts_3gw",
        "rolling_defcon_3gw",
        "chance_of_playing_next_round",
    ]
    for col in [*model_cols, *expected_new]:
        assert col in FEATURE_LABELS, f"Missing FEATURE_LABELS entry for {col}"
        label = FEATURE_LABELS[col]
        assert label.strip()
        assert "_" not in label
        assert "—" not in label


def test_humanize_feature_known_and_fallback():
    assert humanize_feature("rolling_pts_3gw") == "3-GW points avg"
    assert humanize_feature("rolling_xg_3gw") == "3-GW xG avg"
    assert humanize_feature("fdr_next") == "Fixture difficulty"
    assert humanize_feature("opp_goals_conceded_avg") == "Opponent goals conceded"
    assert humanize_feature("n_fixtures_next") == "Fixtures next GW"
    assert humanize_feature("rolling_minutes_3gw") == "3-GW minutes avg"
    assert humanize_feature("chance_of_playing_next_round") == "Availability %"
    assert humanize_feature("custom_expected_bonus") == "Custom expected bonus"
    assert humanize_feature("") == ""


def test_feature_buckets_cover_five_canonical_groups():
    assert list(FEATURE_BUCKETS.keys()) == [
        "Recent form",
        "Underlying stats",
        "Fixture",
        "Minutes & availability",
        "Role & value",
    ]
    assert bucket_for_feature("rolling_pts_3gw") == "Recent form"
    assert bucket_for_feature("form_streak") == "Recent form"
    assert bucket_for_feature("rolling_bps_3gw") == "Recent form"
    assert bucket_for_feature("rolling_saves_3gw") == "Recent form"
    assert bucket_for_feature("rolling_defcon_3gw") == "Recent form"

    assert bucket_for_feature("rolling_xg_3gw") == "Underlying stats"
    assert bucket_for_feature("rolling_xa_5gw") == "Underlying stats"
    assert bucket_for_feature("xg_overperformance") == "Underlying stats"
    assert bucket_for_feature("shots_per_90") == "Underlying stats"
    assert bucket_for_feature("key_passes_per_90") == "Underlying stats"
    assert bucket_for_feature("ict_index") == "Underlying stats"
    assert bucket_for_feature("threat") == "Underlying stats"
    assert bucket_for_feature("creativity") == "Underlying stats"
    assert bucket_for_feature("influence") == "Underlying stats"

    assert bucket_for_feature("fdr_next") == "Fixture"
    assert bucket_for_feature("fdr_next3") == "Fixture"
    assert bucket_for_feature("is_home_next") == "Fixture"
    assert bucket_for_feature("has_fixture") == "Fixture"
    assert bucket_for_feature("n_fixtures_next") == "Fixture"
    assert bucket_for_feature("opp_goals_conceded_avg") == "Fixture"

    assert bucket_for_feature("rolling_minutes_3gw") == "Minutes & availability"
    assert bucket_for_feature("minutes_consistency") == "Minutes & availability"
    assert bucket_for_feature("blank_gw_flag") == "Minutes & availability"
    assert bucket_for_feature("rolling_starts_3gw") == "Minutes & availability"
    assert bucket_for_feature("chance_of_playing_next_round") == "Minutes & availability"

    assert bucket_for_feature("value") == "Role & value"
    assert bucket_for_feature("now_cost") == "Role & value"
    assert bucket_for_feature("ownership_pct") == "Role & value"
    assert bucket_for_feature("is_differential") == "Role & value"
    assert bucket_for_feature("pos_mid") == "Role & value"
    assert bucket_for_feature("is_fwd") == "Role & value"


def test_build_shap_insights_bucket_sums_sorting_and_takeaway():
    feature_cols = [
        "rolling_xg_3gw",
        "rolling_xa_3gw",
        "fdr_next",
        "is_home_next",
        "rolling_minutes_3gw",
        "rolling_pts_3gw",
        "value",
    ]
    shap_values = [0.70, 0.40, 0.45, 0.15, -0.30, 0.10, -0.05]

    result = build_shap_insights(
        feature_cols=feature_cols,
        shap_values=shap_values,
        predicted_pts=6.4,
        player_row={"status": "a", "rolling_minutes_3gw": 88, "minutes": 1400},
        pos_mae=1.5,
    )

    assert isinstance(result, html.Div)
    assert result.className == "shap-summary"
    _assert_editorial_clean(result)

    summary_nodes = [c for c in _walk_components(result) if getattr(c, "className", "") == "shap-summary-text"]
    assert len(summary_nodes) == 1
    takeaway = _extract_text(summary_nodes[0])
    assert "Projected at 6.4 pts" in takeaway
    assert "Underlying stats (+1.1)" in takeaway
    assert "Fixture (+0.6)" in takeaway
    assert "Minutes & availability (-0.3)" in takeaway

    bucket_containers = [c for c in _walk_components(result) if getattr(c, "className", "") == "shap-buckets"]
    assert len(bucket_containers) == 1
    pills = bucket_containers[0].children
    assert len(pills) == 5

    # Sorted by abs(impact): Underlying stats (1.10), Fixture (0.60), Minutes (-0.30), Recent form (0.10), Role (-0.05)
    pill_texts = [_extract_text(p) for p in pills]
    assert pill_texts == [
        "Underlying stats +1.10",
        "Fixture +0.60",
        "Minutes & availability -0.30",
        "Recent form +0.10",
        "Role & value -0.05",
    ]
    assert pills[0].className == "shap-bucket shap-bucket-pos"
    assert pills[1].className == "shap-bucket shap-bucket-pos"
    assert pills[2].className == "shap-bucket shap-bucket-neg"
    assert pills[3].className == "shap-bucket shap-bucket-pos"
    assert pills[4].className == "shap-bucket shap-bucket-neg"


def test_build_shap_insights_only_positive_only_negative_and_neutral():
    pos_only = build_shap_insights(
        ["rolling_pts_3gw", "fdr_next"],
        [0.8, 0.4],
        7.2,
        {},
    )
    pos_text = _extract_text(pos_only)
    assert "lifted mainly by Recent form (+0.8) and Fixture (+0.4)" in pos_text
    assert "no major downward drag" in pos_text
    _assert_editorial_clean(pos_only)

    neg_only = build_shap_insights(
        ["rolling_minutes_3gw", "fdr_next"],
        [-0.9, -0.3],
        1.8,
        {},
    )
    neg_text = _extract_text(neg_only)
    assert "weighed down mainly by Minutes & availability (-0.9) and Fixture (-0.3)" in neg_text
    _assert_editorial_clean(neg_only)

    neutral = build_shap_insights(
        ["rolling_pts_3gw", "fdr_next"],
        [0.001, -0.002],
        3.0,
        {},
    )
    neutral_text = _extract_text(neutral)
    assert "league baseline" in neutral_text
    pills = [c for c in _walk_components(neutral) if "shap-bucket" in (getattr(c, "className", "") or "").split()]
    assert all(p.className == "shap-bucket" for p in pills)
    _assert_editorial_clean(neutral)


@pytest.mark.parametrize(
    ("status_code", "expected_label"),
    [
        ("d", "Doubtful"),
        ("i", "Injured"),
        ("s", "Suspended"),
        ("u", "Unavailable"),
    ],
)
def test_build_shap_insights_status_and_uncertainty_badges(status_code, expected_label):
    result = build_shap_insights(
        ["rolling_pts_3gw"],
        [0.4],
        1.0,
        {
            "status": status_code,
            "chance_of_playing_next_round": 50 if status_code == "d" else None,
            "rolling_minutes_3gw": 32.0,
        },
        pos_mae=1.8,
    )
    _assert_editorial_clean(result)

    badges = [c for c in _walk_components(result) if "conf-badge" in (getattr(c, "className", "") or "").split()]
    badge_info = [(b.className, _extract_text(b)) for b in badges]

    # Lower bound clamps at 0.0 when predicted_pts - pos_mae < 0
    assert ("conf-badge", "Typical range: 0.0 to 2.8 pts (±1.8)") in badge_info
    assert ("conf-badge conf-badge-warn", "Limited minutes sample") in badge_info

    status_badges = [txt for cls, txt in badge_info if cls == "conf-badge conf-badge-warn" and expected_label in txt]
    assert len(status_badges) == 1
    if status_code == "d":
        assert "50%" in status_badges[0]


def test_build_shap_insights_low_season_minutes_triggers_badge():
    result = build_shap_insights(
        ["rolling_pts_3gw"],
        [0.2],
        4.0,
        {"status": "a", "rolling_minutes_3gw": 75.0, "minutes": 120},
    )
    badges = [_extract_text(c) for c in _walk_components(result) if "conf-badge-warn" in (getattr(c, "className", "") or "")]
    assert badges == ["Limited minutes sample"]


def test_build_shap_insights_empty_and_numpy_resilience():
    empty_res = build_shap_insights([], [], 3.5, {})
    assert isinstance(empty_res, html.Div)
    assert empty_res.className == "shap-summary"
    assert "Projected at 3.5 pts" in _extract_text(empty_res)
    assert "unavailable" in _extract_text(empty_res).lower()
    _assert_editorial_clean(empty_res)

    arr_2d = np.array([[0.5, float("nan"), -0.2]])
    series_row = pd.Series({"status": "a", "rolling_minutes_3gw": 90})
    res_np = build_shap_insights(
        ["rolling_xg_3gw", "rolling_pts_3gw", "fdr_next"],
        arr_2d,
        5.5,
        series_row,
        pos_mae=1.2,
    )
    assert "Underlying stats (+0.5)" in _extract_text(res_np)
    assert "Fixture (-0.2)" in _extract_text(res_np)
    _assert_editorial_clean(res_np)


# ── Fixture horizon helpers ──────────────────────────────────────────────────


def _sample_teams() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"id": 1, "name": "Arsenal", "short_name": "ARS"},
            {"id": 2, "name": "Bournemouth", "short_name": "BOU"},
            {"id": 3, "name": "Chelsea", "short_name": "CHE"},
            {"id": 4, "name": "Liverpool", "short_name": "LIV"},
        ]
    )


def _sample_fixtures() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # GW 30: ARS vs CHE (SGW), BOU vs LIV (SGW)
            {
                "event": 30,
                "team_h": 1,
                "team_a": 3,
                "team_h_difficulty": 4,
                "team_a_difficulty": 4,
                "kickoff_time": "2026-03-14T15:00:00Z",
            },
            {
                "event": 30,
                "team_h": 2,
                "team_a": 4,
                "team_h_difficulty": 5,
                "team_a_difficulty": 2,
                "kickoff_time": "2026-03-14T17:30:00Z",
            },
            # GW 31: CHE vs LIV only -> ARS & BOU have BGW
            {
                "event": 31,
                "team_h": 3,
                "team_a": 4,
                "team_h_difficulty": None,  # tests default FDR=3 fallback
                "team_a_difficulty": 3,
                "kickoff_time": "2026-03-21T15:00:00Z",
            },
            # GW 32: ARS plays BOU (away) then LIV (home) -> ARS has DGW
            {
                "event": 32,
                "team_h": 1,
                "team_a": 4,
                "team_h_difficulty": 4,
                "team_a_difficulty": 5,
                "kickoff_time": "2026-04-04T19:45:00Z",
            },
            {
                "event": 32,
                "team_h": 2,
                "team_a": 1,
                "team_h_difficulty": 4,
                "team_a_difficulty": 2,
                "kickoff_time": "2026-04-01T15:00:00Z",
            },
            # Postponed fixture without event -> must be ignored cleanly
            {
                "event": None,
                "team_h": 2,
                "team_a": 3,
                "team_h_difficulty": 3,
                "team_a_difficulty": 3,
                "kickoff_time": None,
            },
        ]
    )


def test_compute_team_horizon_sgw_bgw_dgw():
    horizon = compute_team_horizon(_sample_fixtures(), _sample_teams(), start_gw=30, n_gws=3)

    assert set(horizon.keys()) == {1, 2, 3, 4}

    # Arsenal: GW30 SGW (CHE H FDR 4), GW31 BGW, GW32 DGW (BOU A FDR 2, LIV H FDR 4 in kickoff order)
    ars = horizon[1]
    assert [entry["gw"] for entry in ars] == [30, 31, 32]
    assert ars[0]["matches"] == [{"opp": "CHE", "is_home": True, "fdr": 4}]
    assert ars[1]["matches"] == []
    assert ars[2]["matches"] == [
        {"opp": "BOU", "is_home": False, "fdr": 2},
        {"opp": "LIV", "is_home": True, "fdr": 4},
    ]

    # Chelsea: GW31 missing home difficulty defaults to 3
    che = horizon[3]
    assert che[1]["gw"] == 31
    assert che[1]["matches"] == [{"opp": "LIV", "is_home": True, "fdr": 3}]


def test_compute_team_horizon_season_end_cap_and_empty_inputs():
    teams = _sample_teams()
    end_fixtures = pd.DataFrame(
        [
            {"event": 37, "team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 4},
            {"event": 38, "team_h": 2, "team_a": 3, "team_h_difficulty": 3, "team_a_difficulty": 3},
        ]
    )

    capped = compute_team_horizon(end_fixtures, teams, start_gw=37, n_gws=3)
    assert [entry["gw"] for entry in capped[1]] == [37, 38]

    gw38_only = compute_team_horizon(end_fixtures, teams, start_gw=38, n_gws=3)
    assert [entry["gw"] for entry in gw38_only[1]] == [38]

    assert compute_team_horizon(end_fixtures, teams, start_gw=0, n_gws=3) == {}
    assert compute_team_horizon(end_fixtures, teams, start_gw=-2, n_gws=3) == {}
    assert compute_team_horizon(end_fixtures, teams, start_gw=39, n_gws=3) == {}
    assert compute_team_horizon(end_fixtures, teams, start_gw=30, n_gws=0) == {}
    assert compute_team_horizon(pd.DataFrame(), teams, start_gw=30, n_gws=3) == {}
    assert compute_team_horizon(end_fixtures, pd.DataFrame(), start_gw=30, n_gws=3) == {}


def test_render_fixture_pills_bgw_sgw_dgw():
    horizon = [
        {"gw": 30, "matches": [{"opp": "CHE", "is_home": True, "fdr": 4}]},
        {"gw": 31, "matches": []},
        {
            "gw": 32,
            "matches": [
                {"opp": "ARS", "is_home": False, "fdr": 5},
                {"opp": "BOU", "is_home": True, "fdr": 2},
            ],
        },
        {"gw": 33, "matches": [{"opp": "LIV", "is_home": False, "fdr": 5}]},
    ]

    div = render_fixture_pills(horizon, compact=True)
    assert isinstance(div, html.Div)
    assert div.className == "fix-horizon"
    assert len(div.children) == 4
    _assert_editorial_clean(div)

    p0, p1, p2, p3 = div.children
    assert p0.className == "fdr fdr-4"
    assert _extract_text(p0) == "CHE (H)"
    assert "GW 30" in p0.title and "Home" in p0.title and "FDR 4" in p0.title

    assert p1.className == "fdr fdr-bgw"
    assert _extract_text(p1) == "BGW"
    assert p1.title == "GW 31: Blank gameweek"

    assert p2.className == "fdr fdr-dgw"
    assert _extract_text(p2) == "ARS/BOU"
    assert "GW 32" in p2.title and "ARS (A, FDR 5)" in p2.title and "BOU (H, FDR 2)" in p2.title

    assert p3.className == "fdr fdr-5"
    assert _extract_text(p3) == "LIV (A)"
    assert "Away" in p3.title

    # Non-compact variant includes GW prefix
    full_div = render_fixture_pills(horizon[:3], compact=False)
    assert [_extract_text(p) for p in full_div.children] == [
        "GW30 CHE (H)",
        "GW31 BGW",
        "GW32 ARS (A)/BOU (H)",
    ]
    _assert_editorial_clean(full_div)

    # Empty horizon resilience
    empty_div = render_fixture_pills([])
    assert isinstance(empty_div, html.Div)
    assert empty_div.className == "fix-horizon"
    assert empty_div.children == []
