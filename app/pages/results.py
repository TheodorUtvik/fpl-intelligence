"""
GW Results page.
Shows out-of-sample predicted vs actual points from frozen pre-GW snapshots
and season-long calibration metrics (MAE, Spearman rank, Pearson r, Top-15
and Captaincy accuracy vs a naive 3GW form baseline).
"""

from __future__ import annotations

import math

import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from app.components.club_badge import render_club_badge
from app.components.warming_up import warming_up_alert
from app.data_loader import (
    get_calibration_season_options,
    get_latest_gw,
    get_prediction_history_gws,
    get_season_calibration,
    load_fpl_gameweeks,
    load_predictions_for_gw,
)

dash.register_page(__name__, path="/results", name="GW Results")

CHART_GRID   = "rgba(128, 124, 114, 0.22)"
CHART_RULE   = "rgba(128, 124, 114, 0.36)"
CHART_TICK   = "#8d8b82"
TRACE_ACCENT = "#3d7a52"

LOADING_OVERLAY = {
    "visibility": "visible",
    "opacity": 0.45,
    "transition": "opacity 150ms ease",
}


# ── Data helpers ─────────────────────────────────────────────────────────────

def _build_comparison(actual_gw: int) -> tuple[pd.DataFrame, str | None]:
    """
    Compare the frozen pre-GW prediction snapshot for `actual_gw` against
    aggregated actual GW points (summing DGW fixtures before filtering
    minutes > 0). Never runs post-hoc model inference (no in-sample leakage).

    Returns (df, missing_reason).
    """
    try:
        snap = load_predictions_for_gw(actual_gw)
    except FileNotFoundError:
        return pd.DataFrame(), f"No saved pre-GW snapshot for GW {actual_gw}."

    if snap.empty or not {"player_id", "predicted_pts"}.issubset(snap.columns):
        return pd.DataFrame(), f"Saved snapshot for GW {actual_gw} has no usable predictions."

    actuals = load_fpl_gameweeks()
    if actuals.empty or not {"player_id", "round", "total_points", "minutes"}.issubset(actuals.columns):
        return pd.DataFrame(), f"No actual gameweek data available yet for GW {actual_gw}."

    gw_rows = actuals[actuals["round"] == actual_gw]
    if gw_rows.empty:
        return pd.DataFrame(), f"GW {actual_gw} results are not in yet."

    agg_actuals = (
        gw_rows.groupby(["round", "player_id"], as_index=False)
        .agg(actual_pts=("total_points", "sum"), minutes=("minutes", "sum"))
    )
    agg_actuals = agg_actuals[agg_actuals["minutes"] > 0]
    if agg_actuals.empty:
        return pd.DataFrame(), f"No played minutes recorded for GW {actual_gw}."

    df = snap.merge(agg_actuals[["player_id", "actual_pts", "minutes"]], on="player_id", how="inner")
    if df.empty:
        return pd.DataFrame(), f"No overlapping players found for GW {actual_gw}."

    df = df.sort_values("predicted_pts", ascending=False).drop_duplicates("player_id")
    df["diff"] = df["actual_pts"] - df["predicted_pts"]

    for col, default in (("web_name", ""), ("position", ""), ("team_name", "")):
        if col not in df.columns:
            df[col] = default

    keep = [
        "player_id", "web_name", "position", "team_name",
        "predicted_pts", "actual_pts", "diff", "minutes",
    ]
    return df[keep].sort_values("predicted_pts", ascending=False).reset_index(drop=True), None


def _delta_class(val: float) -> str:
    return "up mono" if val >= 0 else "down mono"


def _fmt_corr(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "-"
    return f"{val:.2f}"


def _summary_kpis(df: pd.DataFrame) -> html.Div:
    if df.empty:
        return html.Div()

    top20 = df.head(20)
    mae      = float(df["diff"].abs().mean())
    within2  = float((df["diff"].abs() <= 2).mean() * 100)
    best_idx = top20["diff"].abs().idxmin()
    miss_idx = df["diff"].abs().idxmax()
    best     = df.loc[best_idx]
    miss     = df.loc[miss_idx]
    best_diff = float(best["diff"])
    miss_diff = float(miss["diff"])

    return html.Div(
        [
            html.Div(
                [
                    html.Div("Out-of-sample MAE", className="kpi-label"),
                    html.Div(
                        [f"{mae:.2f}", html.Span("pts", className="unit")],
                        className="kpi-value mono",
                    ),
                ],
                className="kpi",
            ),
            html.Div(
                [
                    html.Div("Within 2 pts", className="kpi-label"),
                    html.Div(
                        [f"{within2:.0f}", html.Span("%", className="unit")],
                        className="kpi-value mono",
                    ),
                ],
                className="kpi",
            ),
            html.Div(
                [
                    html.Div("Best call (top 20)", className="kpi-label"),
                    html.Div(best["web_name"], className="kpi-value serif-val"),
                    html.Div(
                        [html.Span(f"{best_diff:+.1f} pts", className=_delta_class(best_diff))],
                        className="kpi-delta",
                    ),
                ],
                className="kpi",
            ),
            html.Div(
                [
                    html.Div("Biggest miss", className="kpi-label"),
                    html.Div(miss["web_name"], className="kpi-value serif-val"),
                    html.Div(
                        [html.Span(f"{miss_diff:+.1f} pts", className=_delta_class(miss_diff))],
                        className="kpi-delta",
                    ),
                ],
                className="kpi",
            ),
        ],
        className="kpi-grid",
    )


def _results_table(df: pd.DataFrame) -> html.Div:
    rows = []
    for i, (_, row) in enumerate(df.head(30).iterrows(), 1):
        diff     = float(row["diff"])
        diff_cls = "diff-good" if diff > 0 else ("diff-bad" if diff < -1 else "diff-mid")
        pos      = row.get("position", "") or ""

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
                    html.Td(html.Span(pos, className=f"pos-pill pos-{pos}") if pos else "-"),
                    html.Td(render_club_badge(row.get("team_name", ""))),
                    html.Td(f'{row["predicted_pts"]:.2f}', className="right mono text-accent"),
                    html.Td(f'{row["actual_pts"]:.0f}', className="right mono cell-strong"),
                    html.Td(f'{diff:+.2f}', className=f"right mono {diff_cls}"),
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
                        html.Th("Predicted", className="right"),
                        html.Th("Actual",    className="right"),
                        html.Th("Diff",      className="right"),
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        className="data",
    )
    return html.Div(table, className="table-scroll")


def _tab_content(actual_gw: int) -> html.Div:
    df, missing_reason = _build_comparison(actual_gw)

    if df.empty:
        return html.Div(
            dbc.Alert(
                missing_reason or f"No saved pre-GW snapshot for GW {actual_gw}.",
                color="secondary",
            ),
            className="tab-empty",
        )

    return html.Div(
        [
            _summary_kpis(df),
            html.P(
                f"{len(df)} players who featured · sorted by pre-GW predicted pts (top 30 shown)",
                className="meta-note mono text-muted",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(f"GW {actual_gw}: predicted vs actual", className="card-title"),
                            html.Span(f"saved pre-GW {actual_gw} snapshot", className="tag"),
                        ],
                        className="card-hd",
                    ),
                    html.Div(_results_table(df), className="card-body flush"),
                ],
                className="card",
            ),
        ]
    )


# ── Season calibration ───────────────────────────────────────────────────────

def _compute_calibration_metrics(df: pd.DataFrame) -> dict[str, float | int | None]:
    mae          = float(df["diff"].abs().mean())
    within2      = float((df["diff"].abs() <= 2).mean() * 100)
    pearson_r    = df["predicted_pts"].corr(df["actual_pts"], method="pearson")
    spearman_rho = df["predicted_pts"].corr(df["actual_pts"], method="spearman")
    n_gws        = int(df["predict_gw"].nunique())

    has_form = "rolling_pts_3gw" in df.columns and df["rolling_pts_3gw"].notna().any()

    model_top15_list: list[float] = []
    model_cap_list: list[float] = []
    form_top15_list: list[float] = []
    form_cap_list: list[float] = []

    for _, grp in df.groupby("predict_gw"):
        if grp.empty:
            continue
        by_model = grp.sort_values("predicted_pts", ascending=False)
        model_top15_list.append(float(by_model.head(15)["actual_pts"].mean()))
        model_cap_list.append(float(by_model.iloc[0]["actual_pts"]))

        if has_form:
            valid_form = grp.dropna(subset=["rolling_pts_3gw"])
            if not valid_form.empty:
                by_form = valid_form.sort_values("rolling_pts_3gw", ascending=False)
                form_top15_list.append(float(by_form.head(15)["actual_pts"].mean()))
                form_cap_list.append(float(by_form.iloc[0]["actual_pts"]))

    model_top15 = sum(model_top15_list) / len(model_top15_list) if model_top15_list else 0.0
    model_cap   = sum(model_cap_list) / len(model_cap_list) if model_cap_list else 0.0
    form_top15  = sum(form_top15_list) / len(form_top15_list) if form_top15_list else None
    form_cap    = sum(form_cap_list) / len(form_cap_list) if form_cap_list else None

    return {
        "mae": mae,
        "within2": within2,
        "pearson_r": float(pearson_r) if pd.notna(pearson_r) else None,
        "spearman_rho": float(spearman_rho) if pd.notna(spearman_rho) else None,
        "n_gws": n_gws,
        "model_top15": model_top15,
        "model_cap": model_cap,
        "form_top15": form_top15,
        "form_cap": form_cap,
    }


def _calibration_kpis(df: pd.DataFrame) -> html.Div:
    m = _compute_calibration_metrics(df)

    if m["form_top15"] is not None:
        top15_delta = float(m["model_top15"]) - float(m["form_top15"])
        top15_delta_el = [
            html.Span(f"vs 3GW form ({m['form_top15']:.2f}): "),
            html.Span(f"{top15_delta:+.2f}", className=_delta_class(top15_delta)),
        ]
    else:
        top15_delta_el = [html.Span("avg actual pts per GW")]

    if m["form_cap"] is not None:
        cap_delta = float(m["model_cap"]) - float(m["form_cap"])
        cap_delta_el = [
            html.Span(f"vs form pick ({m['form_cap']:.2f}): "),
            html.Span(f"{cap_delta:+.2f}", className=_delta_class(cap_delta)),
        ]
    else:
        cap_delta_el = [html.Span("top predicted pick avg")]

    return html.Div(
        [
            html.Div(
                [
                    html.Div("Out-of-sample MAE", className="kpi-label"),
                    html.Div(
                        [f"{m['mae']:.2f}", html.Span("pts", className="unit")],
                        className="kpi-value mono",
                    ),
                    html.Div(
                        [html.Span(f"{m['within2']:.0f}% within 2 pts · {m['n_gws']} GWs")],
                        className="kpi-delta",
                    ),
                ],
                className="kpi",
            ),
            html.Div(
                [
                    html.Div("Spearman rank (ρ)", className="kpi-label"),
                    html.Div(_fmt_corr(m["spearman_rho"]), className="kpi-value mono"),
                    html.Div(
                        [html.Span(f"Pearson r: {_fmt_corr(m['pearson_r'])}")],
                        className="kpi-delta",
                    ),
                ],
                className="kpi",
            ),
            html.Div(
                [
                    html.Div("Top-15 avg actual", className="kpi-label"),
                    html.Div(
                        [f"{m['model_top15']:.2f}", html.Span("pts", className="unit")],
                        className="kpi-value mono",
                    ),
                    html.Div(top15_delta_el, className="kpi-delta"),
                ],
                className="kpi",
            ),
            html.Div(
                [
                    html.Div("Captain pick avg", className="kpi-label"),
                    html.Div(
                        [f"{m['model_cap']:.2f}", html.Span("pts", className="unit")],
                        className="kpi-value mono",
                    ),
                    html.Div(cap_delta_el, className="kpi-delta"),
                ],
                className="kpi",
            ),
        ],
        className="kpi-grid",
    )


def _calibration_scatter(df: pd.DataFrame) -> go.Figure:
    lo = min(float(df["predicted_pts"].min()), float(df["actual_pts"].min()), 0.0)
    hi = max(float(df["predicted_pts"].max()), float(df["actual_pts"].max()))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["predicted_pts"],
            y=df["actual_pts"],
            mode="markers",
            marker=dict(color=TRACE_ACCENT, size=6, opacity=0.45),
            hovertext=df.get("web_name"),
            hoverinfo="text+x+y",
            name="Player-gameweeks",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            line=dict(color=CHART_TICK, dash="dash", width=1),
            name="Perfect prediction",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=44, r=20, t=12, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        xaxis=dict(
            title="Predicted pts",
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            zeroline=False,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
        yaxis=dict(
            title="Actual pts",
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            zeroline=False,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
        font=dict(color=CHART_TICK, family="JetBrains Mono, monospace", size=11),
    )
    return fig


def _calibration_mae_by_gw(df: pd.DataFrame) -> go.Figure:
    per_gw = df.groupby("predict_gw")["diff"].apply(lambda s: s.abs().mean()).sort_index()
    fig = go.Figure(
        go.Bar(
            x=[f"GW{g}" for g in per_gw.index],
            y=per_gw.values.round(2),
            marker_color=TRACE_ACCENT,
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=44, r=20, t=12, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
        yaxis=dict(
            title="Out-of-sample MAE (pts)",
            gridcolor=CHART_GRID,
            linecolor=CHART_RULE,
            zeroline=False,
            tickfont=dict(size=10, color=CHART_TICK),
        ),
        font=dict(color=CHART_TICK, family="JetBrains Mono, monospace", size=11),
    )
    return fig


def _worst_misses_table(df: pd.DataFrame, season_key: str, n: int = 15) -> html.Div:
    worst = df.reindex(df["diff"].abs().sort_values(ascending=False).index).head(n)
    link_players = season_key == "current"
    rows = []
    for i, (_, row) in enumerate(worst.iterrows(), 1):
        diff = float(row["diff"])
        diff_cls = "diff-good" if diff > 0 else ("diff-bad" if diff < -1 else "diff-mid")
        name = str(row.get("web_name", row["player_id"]))
        pos  = row.get("position", "") if pd.notna(row.get("position", None)) else ""
        club = row.get("team_name", "") if pd.notna(row.get("team_name", None)) else ""

        player_cell = (
            dcc.Link(name, href=f"/player/{int(row['player_id'])}", className="player-link")
            if link_players
            else html.Span(name, className="player-name-plain")
        )
        rows.append(
            html.Tr(
                [
                    html.Td(i, className="mono rank-num"),
                    html.Td(f"GW{int(row['predict_gw'])}", className="mono"),
                    html.Td(player_cell),
                    html.Td(html.Span(pos, className=f"pos-pill pos-{pos}") if pos else "-"),
                    html.Td(render_club_badge(club)),
                    html.Td(f'{row["predicted_pts"]:.2f}', className="right mono text-accent"),
                    html.Td(f'{row["actual_pts"]:.0f}', className="right mono cell-strong"),
                    html.Td(f'{diff:+.2f}', className=f"right mono {diff_cls}"),
                ]
            )
        )
    table = html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("#"),
                        html.Th("GW"),
                        html.Th("Player"),
                        html.Th("Pos"),
                        html.Th("Club"),
                        html.Th("Predicted", className="right"),
                        html.Th("Actual",    className="right"),
                        html.Th("Diff",      className="right"),
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        className="data",
    )
    return html.Div(table, className="table-scroll")


@callback(
    Output("results-calibration-body", "children"),
    Input("results-season-select", "value"),
)
def update_calibration(season_key):
    if not season_key:
        return dbc.Alert("No prediction history available yet for any season.", color="secondary")

    df = get_season_calibration(season_key)
    if df.empty:
        return dbc.Alert(f"No usable prediction snapshots found for {season_key}.", color="secondary")

    return html.Div(
        [
            _calibration_kpis(df),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div("Predicted vs actual", className="card-title"),
                                    html.Span(f"{len(df)} player-gameweeks", className="tag"),
                                ],
                                className="card-hd",
                            ),
                            html.Div(
                                dcc.Graph(
                                    figure=_calibration_scatter(df),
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
                                    html.Div("Out-of-sample MAE by gameweek", className="card-title"),
                                ],
                                className="card-hd",
                            ),
                            html.Div(
                                dcc.Graph(
                                    figure=_calibration_mae_by_gw(df),
                                    config={"displayModeBar": False, "responsive": True},
                                ),
                                className="card-body chart-body",
                            ),
                        ],
                        className="card",
                    ),
                ],
                className="grid-2",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("Biggest misses", className="card-title"),
                            html.Span(
                                "honest calibration: where the model was wrong, not just where it was right",
                                className="tag",
                            ),
                        ],
                        className="card-hd",
                    ),
                    html.Div(_worst_misses_table(df, season_key), className="card-body flush"),
                ],
                className="card",
            ),
        ]
    )


# ── Layout ───────────────────────────────────────────────────────────────────

def layout():
    latest_gw      = get_latest_gw()
    season_opts    = get_calibration_season_options()
    default_season = season_opts[0]["value"] if season_opts else None

    if latest_gw < 1 and not season_opts:
        return warming_up_alert("GW Results")

    if latest_gw >= 1:
        completed_gws = [gw for gw in range(min(latest_gw, 38), max(min(latest_gw, 38) - 4, 0), -1)]
        saved_gws = set(get_prediction_history_gws())
        default_tab_gw = next((gw for gw in completed_gws if gw in saved_gws), completed_gws[0])
        tabs = [
            dbc.Tab(
                _tab_content(actual_gw),
                label=f"GW {actual_gw} · latest" if actual_gw == default_tab_gw else f"GW {actual_gw}",
                tab_id=f"tab-{actual_gw}",
            )
            for actual_gw in completed_gws
        ]
        recent_section = dcc.Loading(
            dbc.Tabs(tabs, active_tab=f"tab-{default_tab_gw}", id="results-gw-tabs"),
            delay_show=250,
            overlay_style=LOADING_OVERLAY,
        )
    else:
        recent_section = warming_up_alert("Current-season GW results", inline=True)

    return html.Div(
        [
            # Page header
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("History · GW Results", className="page-eyebrow"),
                            html.H1("Model performance", className="page-title serif"),
                            html.P(
                                "Out-of-sample predicted vs actual points from frozen pre-GW "
                                "snapshots. Green diff marks players who outscored forecast.",
                                className="page-desc",
                            ),
                        ]
                    ),
                ],
                className="page-head",
            ),

            # Season calibration
            html.Section(
                [
                    html.Div("Season calibration", className="section-heading card-title"),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div("Season", className="control-label"),
                                    dbc.Select(
                                        id="results-season-select",
                                        options=season_opts,
                                        value=default_season,
                                    ),
                                ],
                                className="control-group control-season",
                            ),
                        ],
                        className="controls-bar",
                    ),
                    dcc.Loading(
                        html.Div(id="results-calibration-body"),
                        delay_show=250,
                        overlay_style=LOADING_OVERLAY,
                    ),
                ],
                className="section-block",
            ),

            # Recent gameweeks
            html.Section(
                [
                    html.Div("Recent completed gameweeks", className="section-heading card-title"),
                    recent_section,
                ],
                className="section-block",
            ),
        ],
        className="page",
    )
