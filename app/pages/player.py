"""
Player profile page (/player/<player_id>).
Shows GW-by-GW actual points and rolling form, xG/xA trends, upcoming
fixtures, and SHAP feature contributions with plain-English insights.
"""

from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html

from app.components.club_badge import render_club_badge
from app.components.warming_up import warming_up_alert
from app.data_loader import (
    get_latest_gw,
    get_players_with_predictions,
    get_positional_mae,
    get_predict_gw,
    get_predictor,
    get_team_horizon,
    load_features,
    load_fpl_gameweeks,
    load_fpl_players,
    predictions_available,
)

dash.register_page(__name__, path_template="/player/<player_id>", name="Player")

# Adaptive chart tokens (transparent canvas + semantic trace accents; re-themed via Plotly.relayout)
CHART_GRID = "rgba(128, 124, 114, 0.22)"
CHART_RULE = "rgba(128, 124, 114, 0.36)"
CHART_TICK = "#8d8b82"
TRACE_ACCENT = "#3d7a52"
TRACE_BLUE   = "#4a6fb5"
TRACE_BAD    = "#b5553a"
TRACE_WARN   = "#c8a84a"

STATUS_LABELS = {
    "d": "Doubtful",
    "i": "Injured",
    "s": "Suspended",
    "u": "Unavailable",
    "n": "Not in squad",
}


# ── Lazy helpers for parallel component modules ──────────────────────────────

def _get_feature_labels() -> dict[str, str]:
    try:
        from app.components.shap_summary import FEATURE_LABELS  # noqa: PLC0415
        return FEATURE_LABELS
    except ImportError:
        return {}


def _label_for_feature(col: str, labels: dict[str, str]) -> str:
    if col in labels:
        return labels[col]
    return col.replace("_", " ").strip().title()


def _build_shap_insights_block(
    feature_cols: list[str],
    shap_values: list[float],
    predicted_pts: float,
    player_row: dict,
    pos_mae: float | None = None,
) -> html.Div | None:
    try:
        from app.components.shap_summary import build_shap_insights  # noqa: PLC0415
        return build_shap_insights(
            feature_cols=feature_cols,
            shap_values=shap_values,
            predicted_pts=predicted_pts,
            player_row=player_row,
            pos_mae=pos_mae,
        )
    except ImportError:
        return None


def _render_fixture_pills_block(horizon: list[dict], compact: bool = False) -> html.Div:
    try:
        from app.components.fixture_horizon import render_fixture_pills  # noqa: PLC0415
        return render_fixture_pills(horizon, compact=compact)
    except ImportError:
        return html.Div([], className="fix-horizon")


# ── Chart helpers ────────────────────────────────────────────────────────────

def _chart_base(**kwargs) -> dict:
    base = dict(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=CHART_TICK, family="JetBrains Mono, monospace", size=11),
        margin=dict(t=16, b=36, l=44, r=16),
        xaxis=dict(
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            zeroline=False,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
        yaxis=dict(
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            zeroline=False,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=CHART_TICK, size=10),
        ),
    )
    base.update(kwargs)
    return base


def _aggregate_player_gameweeks(gameweeks: pd.DataFrame, player_id: int) -> pd.DataFrame:
    """Return per-GW actual points summed across double-gameweek fixtures."""
    if gameweeks.empty or not {"player_id", "round", "total_points"}.issubset(gameweeks.columns):
        return pd.DataFrame(columns=["round", "total_points", "rolling_3gw"])
    sub = gameweeks[gameweeks["player_id"] == player_id]
    if sub.empty:
        return pd.DataFrame(columns=["round", "total_points", "rolling_3gw"])
    agg = (
        sub.groupby("round", as_index=False)
        .agg(total_points=("total_points", "sum"))
        .sort_values("round")
        .reset_index(drop=True)
    )
    agg["rolling_3gw"] = agg["total_points"].rolling(3, min_periods=1).mean()
    return agg


def _form_chart(
    gw_actuals: pd.DataFrame,
    player_features: pd.DataFrame,
    predict_gw: int = 0,
    predicted_pts: float | None = None,
    pred_available: bool = False,
) -> go.Figure:
    fig = go.Figure()

    if not gw_actuals.empty:
        fig.add_trace(go.Bar(
            x=gw_actuals["round"],
            y=gw_actuals["total_points"],
            name="Actual pts",
            marker_color=TRACE_BLUE,
            opacity=0.72,
        ))
        fig.add_trace(go.Scatter(
            x=gw_actuals["round"],
            y=gw_actuals["rolling_3gw"].round(2),
            name="3GW rolling avg",
            line={"color": TRACE_ACCENT, "width": 2},
            mode="lines+markers",
            marker=dict(size=4),
        ))
    elif not player_features.empty and {"round", "rolling_pts_3gw"}.issubset(player_features.columns):
        fig.add_trace(go.Scatter(
            x=player_features["round"],
            y=player_features["rolling_pts_3gw"],
            name="3GW rolling avg",
            line={"color": TRACE_ACCENT, "width": 2},
            mode="lines+markers",
            marker=dict(size=4),
        ))

    if pred_available and predict_gw > 0 and predicted_pts is not None:
        fig.add_trace(go.Scatter(
            x=[predict_gw],
            y=[round(float(predicted_pts), 2)],
            name=f"GW {predict_gw} forecast",
            mode="markers+text",
            text=[f"{predicted_pts:.1f}"],
            textposition="top center",
            marker=dict(color=TRACE_ACCENT, size=10, symbol="diamond"),
            textfont=dict(color=TRACE_ACCENT, size=10),
        ))

    fig.update_layout(**_chart_base(
        height=270,
        barmode="overlay",
        xaxis=dict(
            title="Gameweek",
            dtick=1,
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            zeroline=False,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
        yaxis=dict(
            title="Points",
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            zeroline=False,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
    ))
    return fig


def _xg_chart(history: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not history.empty and {"round", "rolling_xg_3gw", "rolling_xa_3gw"}.issubset(history.columns):
        fig.add_trace(go.Scatter(
            x=history["round"],
            y=history["rolling_xg_3gw"],
            name="xG (3GW)",
            line={"color": TRACE_ACCENT, "width": 2},
            mode="lines+markers",
            marker=dict(size=5),
        ))
        fig.add_trace(go.Scatter(
            x=history["round"],
            y=history["rolling_xa_3gw"],
            name="xA (3GW)",
            line={"color": TRACE_WARN, "width": 2, "dash": "dot"},
            mode="lines+markers",
            marker=dict(size=5),
        ))
    fig.update_layout(**_chart_base(
        height=230,
        xaxis=dict(
            title="Gameweek",
            dtick=1,
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            zeroline=False,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
        yaxis=dict(
            title="xG / xA",
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            zeroline=False,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
    ))
    return fig


def _extract_shap_values(player_row: pd.Series, predictor) -> tuple[list[str], np.ndarray]:
    """Safely extract 1D float SHAP values from shap.Explanation or array output."""
    feature_cols = list(predictor.feature_cols)
    X = pd.DataFrame([player_row[feature_cols].values], columns=feature_cols)
    sv = predictor.explain(X)
    raw = sv.values[0] if hasattr(sv, "values") else sv[0]
    vals = np.asarray(raw, dtype=float).ravel()
    return feature_cols, vals


def _shap_chart(feature_cols: list[str], vals: np.ndarray) -> go.Figure:
    labels_map = _get_feature_labels()
    top_n = min(12, len(vals))
    order = np.argsort(np.abs(vals))[-top_n:]
    top_vals = vals[order]
    top_labels = [_label_for_feature(feature_cols[i], labels_map) for i in order]
    colours = [TRACE_ACCENT if v >= 0 else TRACE_BAD for v in top_vals]

    fig = go.Figure(go.Bar(
        x=top_vals,
        y=top_labels,
        orientation="h",
        marker_color=colours,
        text=[f"{v:+.2f}" for v in top_vals],
        textposition="outside",
        cliponaxis=False,
        textfont=dict(color=CHART_TICK, size=10),
    ))
    fig.add_vline(x=0, line_color=CHART_RULE, line_width=1)
    fig.update_layout(**_chart_base(
        height=340,
        margin=dict(t=12, b=36, l=160, r=44),
        showlegend=False,
        xaxis=dict(
            title="SHAP contribution (pts)",
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            zeroline=False,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
        yaxis=dict(
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            zeroline=False,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
    ))
    return fig


def _status_pill(status: str | None) -> html.Span | None:
    if not status or status == "a":
        return None
    label = STATUS_LABELS.get(status, status.upper())
    css_code = status if status in ("d", "i", "s", "u") else "u"
    return html.Span(label, className=f"status-pill status-{css_code}")


# ── Page layout ──────────────────────────────────────────────────────────────

def layout(player_id=None):
    if player_id is None:
        return html.Div(
            [
                dcc.Link("← Top 50", href="/top50", className="player-link mono text-muted"),
                dbc.Alert("No player ID provided.", color="warning"),
            ],
            className="page",
        )

    try:
        pid = int(player_id)
    except (ValueError, TypeError):
        return html.Div(
            [
                dcc.Link("← Top 50", href="/top50", className="player-link mono text-muted"),
                dbc.Alert("Invalid player ID.", color="danger"),
            ],
            className="page",
        )

    players   = get_players_with_predictions()
    features  = load_features()
    predictor = get_predictor()
    latest_gw = get_latest_gw()
    predict_gw = get_predict_gw()

    if players.empty:
        return warming_up_alert("Player profile")

    player_meta = players[players["player_id"] == pid]
    if player_meta.empty:
        return html.Div(
            [
                dcc.Link("← Top 50", href="/top50", className="player-link mono text-muted"),
                dbc.Alert(f"Player {pid} not found.", color="warning"),
            ],
            className="page",
        )

    if not features.empty and {"player_id", "round"}.issubset(features.columns):
        player_features = features[features["player_id"] == pid].sort_values("round").reset_index(drop=True)
    else:
        player_features = pd.DataFrame()

    meta        = player_meta.iloc[0]
    name        = meta["web_name"]
    position    = meta["position"]
    team_name   = meta.get("team_name", "")
    team_id     = int(meta["team"]) if pd.notna(meta.get("team")) else None
    status      = meta.get("status", "a")
    cost        = float(meta["now_cost"])
    pred_pts    = float(meta["predicted_pts"])
    pred_avail  = bool(meta.get("prediction_available", True))
    ownership   = float(meta.get("ownership_pct", 0) or 0)
    pts_per_m   = float(meta.get("pts_per_million", 0) or 0)

    # Extra availability fields from raw FPL players table for confidence badges
    raw_extra: dict = {"status": status}
    raw_fpl = load_fpl_players()
    if not raw_fpl.empty and "id" in raw_fpl.columns:
        raw_match = raw_fpl[raw_fpl["id"] == pid]
        if not raw_match.empty:
            raw_row = raw_match.iloc[0]
            for extra_col in ("minutes", "chance_of_playing_next_round"):
                if extra_col in raw_match.columns and pd.notna(raw_row.get(extra_col)):
                    raw_extra[extra_col] = raw_row[extra_col]

    gameweeks  = load_fpl_gameweeks()
    gw_actuals = _aggregate_player_gameweeks(gameweeks, pid)

    horizon_map = get_team_horizon(n_gws=3)
    team_horizon = horizon_map.get(team_id, []) if team_id is not None else []

    form_fig = _form_chart(
        gw_actuals=gw_actuals,
        player_features=player_features,
        predict_gw=predict_gw,
        predicted_pts=pred_pts,
        pred_available=pred_avail and predictions_available(),
    )
    xg_fig = _xg_chart(player_features)

    # SHAP explanation + editorial summary
    latest_row = (
        player_features[player_features["round"] == latest_gw]
        if not player_features.empty and latest_gw > 0
        else pd.DataFrame()
    )
    shap_content: html.Div | dbc.Alert | str = ""
    if predictor is not None and not latest_row.empty:
        try:
            row_series = latest_row.iloc[0]
            feature_cols, vals = _extract_shap_values(row_series, predictor)
            shap_fig = _shap_chart(feature_cols, vals)
            pos_mae_map = get_positional_mae("current")
            pos_mae = pos_mae_map.get(position)
            insight_row = {**row_series.to_dict(), **raw_extra}
            insights = _build_shap_insights_block(
                feature_cols=feature_cols,
                shap_values=vals.tolist(),
                predicted_pts=pred_pts,
                player_row=insight_row,
                pos_mae=pos_mae,
            )
            card_children: list = [
                html.Div(
                    [
                        html.Div(
                            "Feature contributions · SHAP (TreeExplainer)",
                            className="card-title",
                        ),
                        html.Span("green lifts forecast", className="tag accent"),
                    ],
                    className="card-hd",
                ),
            ]
            if insights is not None:
                card_children.append(insights)
            card_children.append(
                html.Div(
                    dcc.Graph(
                        figure=shap_fig,
                        config={"displayModeBar": False, "responsive": True},
                    ),
                    className="card-body",
                )
            )
            shap_content = html.Div(card_children, className="card")
        except Exception:
            shap_content = dbc.Alert("SHAP explanation unavailable for this player.", color="secondary")
    elif not predictions_available() or player_features.empty:
        shap_content = dbc.Alert(
            "No feature history is available yet to compute SHAP contributions for this player.",
            color="secondary",
        )

    status_badge = _status_pill(status)
    meta_badges: list = [html.Span(position, className=f"pos-pill pos-{position}")]
    if status_badge is not None:
        meta_badges.extend([" ", status_badge])

    forecast_caption = (
        f"GW {predict_gw} forecast: {pred_pts:.2f} pts"
        if pred_avail and predict_gw > 0
        else "No active forecast yet"
    )

    return html.Div(
        [
            # Page header
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                dcc.Link(
                                    "← Top 50",
                                    href="/top50",
                                    className="player-link mono text-muted",
                                ),
                                className="page-eyebrow",
                            ),
                            html.Div(
                                [
                                    html.Span(position),
                                    html.Span(" · "),
                                    render_club_badge(team_name),
                                ],
                                className="page-eyebrow",
                            ),
                            html.H1(name, className="page-title serif"),
                        ]
                    ),
                    html.Div(
                        [
                            html.Div(meta_badges),
                            html.Span(forecast_caption, className="mono text-muted"),
                            _render_fixture_pills_block(team_horizon, compact=False)
                            if team_horizon
                            else "",
                        ],
                        className="page-head-meta",
                    ),
                ],
                className="page-head",
            ),

            # KPI strip
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                f"GW {predict_gw} forecast" if predict_gw > 0 else "Predicted pts",
                                className="kpi-label",
                            ),
                            html.Div(
                                [f"{pred_pts:.2f}" if pred_avail else "-", html.Span("pts", className="unit")],
                                className="kpi-value mono",
                            ),
                        ],
                        className="kpi",
                    ),
                    html.Div(
                        [
                            html.Div("Cost", className="kpi-label"),
                            html.Div(
                                [f"£{cost:.1f}", html.Span("m", className="unit")],
                                className="kpi-value mono",
                            ),
                        ],
                        className="kpi",
                    ),
                    html.Div(
                        [
                            html.Div("pts / £m", className="kpi-label"),
                            html.Div(
                                f"{pts_per_m:.2f}" if pred_avail else "-",
                                className="kpi-value mono",
                            ),
                        ],
                        className="kpi",
                    ),
                    html.Div(
                        [
                            html.Div("Ownership", className="kpi-label"),
                            html.Div(
                                [f"{ownership:.1f}", html.Span("%", className="unit")],
                                className="kpi-value mono",
                            ),
                        ],
                        className="kpi",
                    ),
                ],
                className="kpi-grid",
            ),

            # Form chart
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("Points per gameweek", className="card-title"),
                            html.Span("bars: actual (DGW summed) · line: 3GW rolling avg", className="tag"),
                        ],
                        className="card-hd",
                    ),
                    html.Div(
                        dcc.Graph(
                            figure=form_fig,
                            config={"displayModeBar": False, "responsive": True},
                        ),
                        className="card-body chart-body",
                    ),
                ],
                className="card",
            ),

            # xG/xA chart
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("xG & xA rolling 3GW average", className="card-title"),
                            html.Span("Understat", className="tag"),
                        ],
                        className="card-hd",
                    ),
                    html.Div(
                        dcc.Graph(
                            figure=xg_fig,
                            config={"displayModeBar": False, "responsive": True},
                        ),
                        className="card-body chart-body",
                    ),
                ],
                className="card",
            ),

            # SHAP insights + waterfall
            shap_content,
        ],
        className="page",
    )
