"""Plain-English SHAP explanation and confidence helpers for player profiles.

Groups raw model feature contributions into five editorial buckets, generates
a concise takeaway sentence, and surfaces uncertainty / availability badges
using CSS classes from ``app/assets/custom.css`` (no inline hex colors or
em-dashes in visible copy).
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from dash import html

FEATURE_LABELS: dict[str, str] = {
    # Recent form
    "rolling_pts_3gw": "3-GW points avg",
    "rolling_pts_5gw": "5-GW points avg",
    "form_streak": "Returns streak (>4 pts)",
    "rolling_bps_3gw": "3-GW BPS avg",
    "rolling_bps_5gw": "5-GW BPS avg",
    "rolling_bonus_3gw": "3-GW bonus avg",
    "rolling_bonus_5gw": "5-GW bonus avg",
    "rolling_saves_3gw": "3-GW saves avg",
    "rolling_saves_5gw": "5-GW saves avg",
    "rolling_defcon_3gw": "3-GW defensive contributions",
    "rolling_defcon_5gw": "5-GW defensive contributions",
    "rolling_defensive_contribution_3gw": "3-GW defensive contributions",
    "rolling_defensive_contribution_5gw": "5-GW defensive contributions",
    "rolling_clean_sheets_3gw": "3-GW clean sheets avg",
    "rolling_clean_sheets_5gw": "5-GW clean sheets avg",
    # Underlying stats
    "rolling_xg_3gw": "3-GW xG avg",
    "rolling_xg_5gw": "5-GW xG avg",
    "rolling_xa_3gw": "3-GW xA avg",
    "rolling_xa_5gw": "5-GW xA avg",
    "rolling_xgi_3gw": "3-GW xGI avg",
    "rolling_xgi_5gw": "5-GW xGI avg",
    "rolling_xgc_3gw": "3-GW xGC avg",
    "rolling_xgc_5gw": "5-GW xGC avg",
    "xg_overperformance": "Goals vs xG (5-GW)",
    "shots_per_90": "Shots per 90",
    "key_passes_per_90": "Key passes per 90",
    "ict_index": "ICT index",
    "rolling_ict_3gw": "3-GW ICT index avg",
    "rolling_ict_5gw": "5-GW ICT index avg",
    "threat": "Attacking threat",
    "rolling_threat_3gw": "3-GW threat avg",
    "rolling_threat_5gw": "5-GW threat avg",
    "creativity": "Creativity",
    "rolling_creativity_3gw": "3-GW creativity avg",
    "rolling_creativity_5gw": "5-GW creativity avg",
    "influence": "Influence",
    "rolling_influence_3gw": "3-GW influence avg",
    "rolling_influence_5gw": "5-GW influence avg",
    # Fixture
    "fdr_next": "Fixture difficulty",
    "fdr_next3": "Next 3-GW difficulty",
    "is_home_next": "Home advantage",
    "has_fixture": "Plays next GW",
    "n_fixtures_next": "Fixtures next GW",
    "opp_goals_conceded_avg": "Opponent goals conceded",
    # Minutes & availability
    "rolling_minutes_3gw": "3-GW minutes avg",
    "rolling_minutes_5gw": "5-GW minutes avg",
    "minutes_consistency": "Minutes consistency",
    "blank_gw_flag": "Missed previous GW",
    "rolling_starts_3gw": "3-GW starts avg",
    "rolling_starts_5gw": "5-GW starts avg",
    "chance_of_playing_next_round": "Availability %",
    "games_played": "Appearances this season",
    # Role & value
    "value": "Player price",
    "now_cost": "Player price",
    "price_change_3gw": "3-GW price change",
    "pts_per_million": "Points per £m",
    "ownership_pct": "Ownership %",
    "ownership_change_3gw": "3-GW ownership trend",
    "is_differential": "Differential (<10% owned)",
    "gw_number": "Gameweek number",
    "is_gkp": "Position: GKP",
    "is_def": "Position: DEF",
    "is_mid": "Position: MID",
    "is_fwd": "Position: FWD",
    "pos_gkp": "Position: GKP",
    "pos_def": "Position: DEF",
    "pos_mid": "Position: MID",
    "pos_fwd": "Position: FWD",
}

FEATURE_BUCKETS: dict[str, tuple[str, ...]] = {
    "Recent form": (
        "rolling_pts_*",
        "form_streak",
        "rolling_bps_*",
        "rolling_bonus_*",
        "rolling_saves_*",
        "rolling_defcon_*",
        "rolling_defensive_contribution_*",
        "rolling_clean_sheets_*",
    ),
    "Underlying stats": (
        "rolling_xg_*",
        "rolling_xa_*",
        "rolling_xgi_*",
        "rolling_xgc_*",
        "xg_overperformance",
        "shots_per_90",
        "key_passes_per_90",
        "ict_*",
        "rolling_ict_*",
        "threat",
        "rolling_threat_*",
        "creativity",
        "rolling_creativity_*",
        "influence",
        "rolling_influence_*",
    ),
    "Fixture": (
        "fdr_next",
        "fdr_next3",
        "fdr_*",
        "is_home_next",
        "has_fixture",
        "n_fixtures_next",
        "opp_goals_conceded_avg",
        "opp_*",
    ),
    "Minutes & availability": (
        "rolling_minutes_*",
        "minutes_consistency",
        "blank_gw_flag",
        "rolling_starts_*",
        "chance_of_playing_next_round",
        "games_played",
    ),
    "Role & value": (
        "value",
        "now_cost",
        "price_change_*",
        "pts_per_million",
        "ownership_pct",
        "ownership_change_*",
        "is_differential",
        "gw_number",
        "pos_*",
        "is_gkp",
        "is_def",
        "is_mid",
        "is_fwd",
    ),
}

STATUS_LABELS: dict[str, str] = {
    "d": "Doubtful",
    "i": "Injured",
    "s": "Suspended",
    "u": "Unavailable",
}

_NARRATIVE_MIN_IMPACT = 0.05
_PILL_SIGN_EPSILON = 0.005


def humanize_feature(col: str) -> str:
    """Return a crisp, plain-English FPL label for a model feature column."""
    if not col:
        return ""
    return FEATURE_LABELS.get(col, col.replace("_", " ").capitalize())


def bucket_for_feature(col: str) -> str:
    """Map a model feature column into one of the five canonical SHAP buckets."""
    for bucket_name, patterns in FEATURE_BUCKETS.items():
        for pattern in patterns:
            if fnmatch.fnmatchcase(col, pattern):
                return bucket_name
    return "Role & value"


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _coerce_shap_values(shap_values: Any) -> list[float]:
    if shap_values is None:
        return []
    raw = shap_values.values if hasattr(shap_values, "values") else shap_values
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        return []
    items = list(raw)
    if len(items) == 1 and isinstance(items[0], Iterable) and not isinstance(items[0], (str, bytes)):
        items = list(items[0])
    result: list[float] = []
    for item in items:
        parsed = _to_float(item)
        result.append(parsed if parsed is not None else 0.0)
    return result


def _build_takeaway(
    predicted_pts: float,
    ranked_buckets: list[tuple[str, float]],
    has_data: bool,
) -> str:
    if not has_data:
        return (
            f"Projected at {predicted_pts:.1f} pts. "
            "Feature contribution breakdown is unavailable for this gameweek."
        )

    pos_drivers = sorted(
        [(name, val) for name, val in ranked_buckets if val >= _NARRATIVE_MIN_IMPACT],
        key=lambda item: item[1],
        reverse=True,
    )
    neg_drags = sorted(
        [(name, val) for name, val in ranked_buckets if val <= -_NARRATIVE_MIN_IMPACT],
        key=lambda item: item[1],
    )

    if pos_drivers and neg_drags:
        if len(pos_drivers) >= 2:
            p1, v1 = pos_drivers[0]
            p2, v2 = pos_drivers[1]
            driver_str = f"{p1} ({v1:+.1f}) and {p2} ({v2:+.1f})"
        else:
            p1, v1 = pos_drivers[0]
            driver_str = f"{p1} ({v1:+.1f})"
        n1, nv1 = neg_drags[0]
        return (
            f"Projected at {predicted_pts:.1f} pts, driven mainly by "
            f"{driver_str}, partly offset by {n1} ({nv1:+.1f})."
        )

    if pos_drivers:
        if len(pos_drivers) >= 2:
            p1, v1 = pos_drivers[0]
            p2, v2 = pos_drivers[1]
            driver_str = f"{p1} ({v1:+.1f}) and {p2} ({v2:+.1f})"
        else:
            p1, v1 = pos_drivers[0]
            driver_str = f"{p1} ({v1:+.1f})"
        return (
            f"Projected at {predicted_pts:.1f} pts, lifted mainly by "
            f"{driver_str} with no major downward drag."
        )

    if neg_drags:
        if len(neg_drags) >= 2:
            n1, nv1 = neg_drags[0]
            n2, nv2 = neg_drags[1]
            drag_str = f"{n1} ({nv1:+.1f}) and {n2} ({nv2:+.1f})"
        else:
            n1, nv1 = neg_drags[0]
            drag_str = f"{n1} ({nv1:+.1f})"
        return f"Projected at {predicted_pts:.1f} pts, weighed down mainly by {drag_str}."

    return (
        f"Projected at {predicted_pts:.1f} pts, right in line with the "
        "league baseline across all feature groups."
    )


def _build_confidence_badges(
    predicted_pts: float,
    player_row: Mapping[str, Any],
    pos_mae: float | None,
) -> list[html.Span]:
    badges: list[html.Span] = []

    mae = _to_float(pos_mae)
    if mae is not None and mae > 0:
        low = max(0.0, predicted_pts - mae)
        high = predicted_pts + mae
        badges.append(
            html.Span(
                f"Typical range: {low:.1f} to {high:.1f} pts (±{mae:.1f})",
                className="conf-badge",
            )
        )

    status = str(player_row.get("status") or "").strip().lower()
    if status in STATUS_LABELS:
        label = STATUS_LABELS[status]
        chance = _to_float(player_row.get("chance_of_playing_next_round"))
        if status == "d" and chance is not None and 0.0 <= chance < 100.0:
            label = f"{label} ({int(round(chance))}%)"
        badges.append(html.Span(label, className="conf-badge conf-badge-warn"))

    roll_min = _to_float(player_row.get("rolling_minutes_3gw"))
    season_min = _to_float(player_row.get("minutes"))
    if (roll_min is not None and roll_min < 45.0) or (season_min is not None and season_min < 180.0):
        badges.append(html.Span("Limited minutes sample", className="conf-badge conf-badge-warn"))

    return badges


def build_shap_insights(
    feature_cols: Sequence[str],
    shap_values: Sequence[float],
    predicted_pts: float,
    player_row: Mapping[str, Any] | None,
    pos_mae: float | None = None,
) -> html.Div:
    """Build the editorial SHAP summary card content for a single player.

    Parameters
    ----------
    feature_cols : Sequence[str]
        Ordered feature column names matching ``shap_values``.
    shap_values : Sequence[float]
        Per-feature SHAP contributions for the player's latest inference row.
    predicted_pts : float
        Model point projection for the upcoming gameweek.
    player_row : Mapping[str, Any] | None
        Player metadata / feature mapping (e.g. ``status``, ``rolling_minutes_3gw``,
        ``minutes``, ``chance_of_playing_next_round``).
    pos_mae : float | None, optional
        Historical out-of-sample MAE for the player's position.

    Returns
    -------
    html.Div
        Editorial ``.shap-summary`` container with takeaway text, confidence
        badges, and signed ``.shap-bucket`` pills sorted by ``abs(impact)``.
    """
    pred = _to_float(predicted_pts)
    pred = pred if pred is not None else 0.0
    row: Mapping[str, Any] = dict(player_row) if player_row is not None else {}

    cols = list(feature_cols) if feature_cols is not None else []
    vals = _coerce_shap_values(shap_values)

    bucket_totals: dict[str, float] = {}
    for col, val in zip(cols, vals):
        bucket = bucket_for_feature(str(col))
        bucket_totals[bucket] = bucket_totals.get(bucket, 0.0) + val

    has_data = bool(bucket_totals)
    ranked_buckets = sorted(
        bucket_totals.items(),
        key=lambda item: abs(item[1]),
        reverse=True,
    )

    summary_text = _build_takeaway(pred, ranked_buckets, has_data=has_data)
    badges = _build_confidence_badges(pred, row, pos_mae)

    bucket_pills: list[html.Span] = []
    for bucket_name, impact in ranked_buckets:
        if impact > _PILL_SIGN_EPSILON:
            pill_cls = "shap-bucket shap-bucket-pos"
            sign_str = f"{impact:+.2f}"
        elif impact < -_PILL_SIGN_EPSILON:
            pill_cls = "shap-bucket shap-bucket-neg"
            sign_str = f"{impact:+.2f}"
        else:
            pill_cls = "shap-bucket"
            sign_str = "0.00"

        bucket_pills.append(
            html.Span(
                [
                    html.Span(bucket_name, className="shap-bucket-label"),
                    html.Span(f" {sign_str}", className="shap-bucket-val mono"),
                ],
                className=pill_cls,
                title=f"{bucket_name}: {sign_str} pts SHAP contribution",
            )
        )

    children: list[Any] = [html.P(summary_text, className="shap-summary-text")]
    if badges:
        children.append(html.Div(badges, className="conf-badges"))
    if bucket_pills:
        children.append(html.Div(bucket_pills, className="shap-buckets"))

    return html.Div(children, className="shap-summary")
