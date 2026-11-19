"""
Home page: pre-deadline overview dashboard.
"""

from __future__ import annotations

import dash
import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html

from app.components.club_badge import render_club_badge
from app.components.warming_up import warming_up_alert
from app.data_loader import (
    get_available_players,
    get_latest_gw,
    get_players_with_predictions,
    get_predict_gw,
    predictions_available,
)

dash.register_page(__name__, path="/", name="Home")

# Adaptive chart tokens (transparent canvas + semantic trace accents; re-themed via Plotly.relayout)
CHART_GRID   = "rgba(128, 124, 114, 0.22)"
CHART_RULE   = "rgba(128, 124, 114, 0.36)"
CHART_TICK   = "#8d8b82"
TRACE_ACCENT = "#3d7a52"

POS_COLOR = {
    "GKP": "#c8a84a",
    "DEF": "#4a6fb5",
    "MID": "#3d7a52",
    "FWD": "#b5553a",
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _filter_eligible(players_df: pd.DataFrame) -> pd.DataFrame:
    eligible = players_df
    if "prediction_available" in eligible.columns:
        eligible = eligible[eligible["prediction_available"].astype(bool)]
    if "status" in eligible.columns:
        eligible = eligible[eligible["status"] == "a"]
    return eligible if not eligible.empty else players_df


def _chart_layout(**kwargs) -> dict:
    base = dict(
        autosize=True,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=CHART_TICK, family="JetBrains Mono, monospace", size=11),
        margin=dict(t=24, b=28, l=44, r=20),
        xaxis=dict(
            gridcolor=CHART_GRID,
            showgrid=True,
            zeroline=False,
            linecolor=CHART_RULE,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
        yaxis=dict(
            gridcolor=CHART_GRID,
            showgrid=True,
            zeroline=False,
            linecolor=CHART_RULE,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
        showlegend=False,
    )
    base.update(kwargs)
    return base


def _avg_pts_by_position(players_df: pd.DataFrame) -> go.Figure:
    positions = ["GKP", "DEF", "MID", "FWD"]
    pos_stats = (
        players_df.groupby("position")["predicted_pts"]
        .mean()
        .reindex(positions)
        .fillna(0.0)
    )
    vals = [round(float(v), 2) for v in pos_stats.values]
    max_val = max(vals) if vals else 0.0
    y_range = [0, round(max_val * 1.22, 2)] if max_val > 0 else [0, 1]

    fig = go.Figure(
        go.Bar(
            x=positions,
            y=vals,
            marker_color=[POS_COLOR[p] for p in positions],
            text=[f"{v:.2f}" for v in vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=CHART_TICK, size=11),
        )
    )
    fig.update_layout(
        **_chart_layout(
            height=220,
            margin=dict(t=28, b=28, l=44, r=16),
            yaxis=dict(
                title="avg predicted pts",
                range=y_range,
                gridcolor=CHART_GRID,
                showgrid=True,
                zeroline=False,
                linecolor=CHART_RULE,
                tickfont=dict(size=10, color=CHART_TICK),
            ),
        )
    )
    return fig


def _top_value_chart(players_df: pd.DataFrame) -> go.Figure:
    top_val = (
        players_df[players_df["predicted_pts"] > 2]
        .sort_values("pts_per_million", ascending=False)
        .head(10)
    )
    if top_val.empty:
        top_val = players_df.sort_values("pts_per_million", ascending=False).head(10)

    x_vals = [round(float(v), 2) for v in top_val["pts_per_million"].fillna(0.0).tolist()]
    max_x  = max(x_vals) if x_vals else 0.0
    x_range = [0, round(max_x * 1.22, 2)] if max_x > 0 else [0, 1]

    fig = go.Figure(
        go.Bar(
            y=top_val["web_name"].tolist(),
            x=x_vals,
            orientation="h",
            marker_color=TRACE_ACCENT,
            text=[f"{v:.2f}" for v in x_vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=CHART_TICK, size=11),
        )
    )
    fig.update_layout(
        **_chart_layout(
            height=290,
            margin=dict(t=16, b=36, l=110, r=48),
            xaxis=dict(
                title="pts / £m",
                range=x_range,
                gridcolor=CHART_GRID,
                showgrid=True,
                zeroline=False,
                linecolor=CHART_RULE,
                tickfont=dict(size=10, color=CHART_TICK),
            ),
            yaxis=dict(
                gridcolor=CHART_GRID,
                showgrid=False,
                zeroline=False,
                linecolor=CHART_RULE,
                autorange="reversed",
                tickfont=dict(size=10, color=CHART_TICK),
            ),
        )
    )
    return fig


def _top_scorers_table(players_df: pd.DataFrame, predict_gw: int) -> html.Div:
    top = players_df.sort_values("predicted_pts", ascending=False).head(10)
    rows = []
    for i, (_, row) in enumerate(top.iterrows(), 1):
        pos = row["position"]
        rows.append(
            html.Tr(
                [
                    html.Td(i, className="mono rank-num"),
                    html.Td(
                        dcc.Link(
                            row["web_name"],
                            href=f"/player/{int(row['player_id'])}",
                            className="player-link",
                        )
                    ),
                    html.Td(html.Span(pos, className=f"pos-pill pos-{pos}")),
                    html.Td(render_club_badge(row.get("team_name", ""))),
                    html.Td(f'£{row["now_cost"]:.1f}m', className="right mono text-muted"),
                    html.Td(
                        f'{row["predicted_pts"]:.2f}',
                        className="right mono text-accent cell-strong",
                    ),
                ]
            )
        )

    table = html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("#"),
                        html.Th("Player"),
                        html.Th("Pos"),
                        html.Th("Club"),
                        html.Th("Cost",              className="right"),
                        html.Th(f"GW {predict_gw} ŷ", className="right"),
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        className="data",
    )
    return html.Div(table, className="table-scroll")


# ── Layout ───────────────────────────────────────────────────────────────────

def layout():
    if not predictions_available():
        return warming_up_alert("Home dashboard")

    players    = get_players_with_predictions()
    latest_gw  = get_latest_gw()
    predict_gw = get_predict_gw()

    if players.empty or predict_gw <= 0:
        return warming_up_alert("Home dashboard")

    avail    = get_available_players()
    eligible = avail if not avail.empty else _filter_eligible(players)

    n_total  = len(players)
    n_avail  = len(avail)
    played   = eligible[eligible["rolling_pts_3gw"] > 0] if "rolling_pts_3gw" in eligible.columns else eligible
    xg_cov   = float((played["rolling_xg_3gw"] > 0).mean()) if len(played) > 0 and "rolling_xg_3gw" in played.columns else 0.0
    top_pick = eligible.sort_values("predicted_pts", ascending=False).iloc[0]

    return html.Div(
        [
            # Page header
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                f"Gameweek {predict_gw} · Pre-deadline briefing",
                                className="page-eyebrow",
                            ),
                            html.H1("The model has opinions this week.", className="page-title serif"),
                            html.P(
                                "XGBoost predictions for every eligible player, filtered through a PuLP ILP "
                                "that finds the optimal squad under FPL's £100m budget and 3-per-club cap.",
                                className="page-desc",
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            html.Span(f"{n_total} players scored"),
                            html.Span(["predicting ", html.Strong(f"GW {predict_gw}")]),
                            html.Span(["based on ", html.Strong(f"GW {min(latest_gw, 38)}"), " data"]),
                        ],
                        className="page-head-meta",
                    ),
                ],
                className="page-head",
            ),

            # KPI grid
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("Predicting for", className="kpi-label"),
                            html.Div(f"GW {predict_gw}", className="kpi-value mono"),
                            html.Div(
                                [html.Span(f"based on GW {min(latest_gw, 38)} data")],
                                className="kpi-delta",
                            ),
                        ],
                        className="kpi",
                    ),
                    html.Div(
                        [
                            html.Div("Top pick", className="kpi-label"),
                            html.Div(
                                dcc.Link(
                                    top_pick["web_name"],
                                    href=f"/player/{int(top_pick['player_id'])}",
                                    className="player-link",
                                ),
                                className="kpi-value serif-val",
                            ),
                            html.Div(
                                [html.Span(f"{top_pick['predicted_pts']:.1f} pts predicted", className="mono")],
                                className="kpi-delta",
                            ),
                        ],
                        className="kpi",
                    ),
                    html.Div(
                        [
                            html.Div("Available players", className="kpi-label"),
                            html.Div(str(n_avail), className="kpi-value mono"),
                            html.Div(
                                [html.Span(f"of {n_total} tracked")],
                                className="kpi-delta",
                            ),
                        ],
                        className="kpi",
                    ),
                    html.Div(
                        [
                            html.Div("xG coverage", className="kpi-label"),
                            html.Div(
                                [
                                    f"{xg_cov:.0%}",
                                    html.Span("active", className="unit"),
                                ],
                                className="kpi-value mono",
                            ),
                            html.Div(
                                [html.Span("FPL Opta xG active")],
                                className="kpi-delta",
                            ),
                        ],
                        className="kpi",
                    ),
                ],
                className="kpi-grid",
            ),

            # Top scorers + charts
            html.Div(
                [
                    # Left: top 10 table
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(f"Top 10 predicted · GW {predict_gw}", className="card-title"),
                                    html.Span("available only", className="tag accent"),
                                ],
                                className="card-hd",
                            ),
                            html.Div(
                                _top_scorers_table(eligible, predict_gw),
                                className="card-body flush",
                            ),
                        ],
                        className="card",
                    ),

                    # Right: two charts stacked
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Div("Avg predicted pts by position", className="card-title"),
                                        ],
                                        className="card-hd",
                                    ),
                                    html.Div(
                                        dcc.Graph(
                                            figure=_avg_pts_by_position(eligible),
                                            config={"displayModeBar": False, "responsive": True},
                                        ),
                                        className="card-body chart-body",
                                    ),
                                ],
                                className="card",
                            ),
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Div("Best value · pts / £m", className="card-title"),
                                            html.Span("pred pts > 2", className="tag"),
                                        ],
                                        className="card-hd",
                                    ),
                                    html.Div(
                                        dcc.Graph(
                                            figure=_top_value_chart(eligible),
                                            config={"displayModeBar": False, "responsive": True},
                                        ),
                                        className="card-body chart-body",
                                    ),
                                ],
                                className="card",
                            ),
                        ],
                        className="col-flex",
                    ),
                ],
                className="grid-2",
            ),

            # CTA banner
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                f"Top pick this week: {top_pick['web_name']}",
                                className="cta-banner-title",
                            ),
                            html.Div(
                                f"{top_pick['position']} · "
                                f"£{top_pick['now_cost']:.1f}m · "
                                f"{top_pick['predicted_pts']:.2f} predicted pts",
                                className="cta-banner-sub",
                            ),
                        ]
                    ),
                    dcc.Link(
                        "Build optimal squad →",
                        href="/optimizer",
                        className="btn-primary-custom",
                    ),
                ],
                className="cta-banner",
            ),
        ],
        className="page",
    )
