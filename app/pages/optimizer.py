"""
Squad Optimizer page.
Runs the ILP solver on button click and renders the result as a pitch visual + table.
"""
from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, dcc, html

from app.components.club_badge import render_club_badge
from app.components.pitch import build_bench, build_pitch
from app.components.warming_up import warming_up_alert
from app.data_loader import (
    get_available_players,
    get_latest_gw,
    get_optimizer,
    predictions_available,
)

dash.register_page(__name__, path="/optimizer", name="Optimizer")

_LOADING_OVERLAY = {
    "visibility": "visible",
    "opacity": 0.45,
    "transition": "opacity 150ms ease",
}


def _player_options(players_df) -> list[dict]:
    if players_df is None or players_df.empty:
        return []
    ordered = players_df.sort_values(
        ["predicted_pts", "now_cost", "web_name"], ascending=[False, False, True]
    )
    return [
        {
            "label": (
                f"{r['web_name']} ({r['position']} · {r.get('team_name', '')} · £{float(r['now_cost']):.1f}m)"
            ),
            "value": int(r["player_id"]),
        }
        for r in ordered.to_dict("records")
    ]


def _empty_state() -> html.Div:
    return html.Div(
        [
            html.Div("Squad Optimizer", className="page-eyebrow"),
            html.H3("Ready to solve"),
            html.P(
                "Choose a squad mode, set your budget, and optionally lock must-have players "
                "or exclude players you want to avoid. Click Run optimizer to compute the highest "
                "projected squad subject to FPL formation and three-per-club limits."
            ),
        ],
        className="empty-state-card",
    )


def _squad_table(squad_df) -> html.Table:
    rows = []
    for pos in ("GKP", "DEF", "MID", "FWD"):
        pos_players = squad_df[squad_df["position"] == pos]
        for _, row in pos_players.iterrows():
            name = row["web_name"]
            cap = (
                " (C)"
                if row.get("is_captain", False)
                else " (VC)"
                if row.get("is_vice_captain", False)
                else ""
            )
            starter = bool(row.get("is_starter", True))
            role = (
                "Starter"
                if starter
                else "GK"
                if pos == "GKP"
                else f"Bench {int(row['bench_order']) - 1}"
            )
            rows.append(
                html.Tr([
                    html.Td(html.Span(pos, className=f"pos-pill pos-{pos}")),
                    html.Td(html.Strong(f"{name}{cap}") if cap else name),
                    html.Td(role),
                    html.Td(render_club_badge(row.get("team_name", ""))),
                    html.Td(f"£{float(row['now_cost']):.1f}m", className="right mono"),
                    html.Td(
                        f"{float(row['predicted_pts']):.2f}",
                        className="right mono text-good mt-delta-good",
                    ),
                ])
            )

    return html.Table(
        [
            html.Thead(
                html.Tr([
                    html.Th("Pos"),
                    html.Th("Player"),
                    html.Th("Role"),
                    html.Th("Club"),
                    html.Th("Cost", className="right"),
                    html.Th("Pred. pts", className="right"),
                ])
            ),
            html.Tbody(rows),
        ],
        className="data",
    )


def layout():
    if not predictions_available():
        return warming_up_alert("Squad Optimizer")

    latest_gw = get_latest_gw()
    player_opts = _player_options(get_available_players())

    return html.Div(
        [
            # Page header
            html.Div(
                [
                    html.Div([
                        html.Div("Actions · Optimizer", className="page-eyebrow"),
                        html.H1("Squad Optimizer", className="page-title serif"),
                        html.P(
                            "Build an optimal 15-player squad, Bench Boost squad, or standalone Starting XI "
                            "within your budget and three players per club.",
                            className="page-desc",
                        ),
                    ]),
                    html.Div(
                        [
                            html.Span(["predicting ", html.Strong(f"GW {latest_gw + 1}")]),
                            html.Span(["based on GW ", html.Strong(str(latest_gw)), " data"]),
                        ],
                        className="page-head-meta",
                    ),
                ],
                className="page-head",
            ),
            # Controls
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div("Chip / Mode", className="control-label"),
                                    dbc.RadioItems(
                                        id="opt-squad-type",
                                        options=[
                                            {"label": "15-man Squad", "value": "squad"},
                                            {"label": "Bench Boost (all 15)", "value": "bench_boost"},
                                            {"label": "Starting XI (11)", "value": "xi"},
                                        ],
                                        value="squad",
                                        inline=True,
                                    ),
                                ],
                                className="control-group",
                            ),
                            html.Div(
                                [
                                    html.Div(
                                        "Budget · £100.0m",
                                        id="opt-budget-label",
                                        className="control-label",
                                    ),
                                    dcc.Slider(
                                        id="opt-budget",
                                        min=70.0,
                                        max=105.0,
                                        step=0.5,
                                        value=100.0,
                                        marks={
                                            70: "£70m",
                                            80: "£80m",
                                            90: "£90m",
                                            100: "£100m",
                                            105: "£105m",
                                        },
                                        tooltip={"placement": "bottom", "always_visible": False},
                                    ),
                                ],
                                className="control-group opt-budget-group",
                            ),
                        ],
                        className="opt-filters",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div("Lock players", className="control-label"),
                                    dcc.Dropdown(
                                        id="opt-locked",
                                        options=player_opts,
                                        value=[],
                                        multi=True,
                                        placeholder="Lock must-have players...",
                                    ),
                                ],
                                className="control-group",
                            ),
                            html.Div(
                                [
                                    html.Div("Exclude players", className="control-label"),
                                    dcc.Dropdown(
                                        id="opt-excluded",
                                        options=player_opts,
                                        value=[],
                                        multi=True,
                                        placeholder="Exclude players...",
                                    ),
                                ],
                                className="control-group",
                            ),
                            html.Div(
                                html.Button(
                                    "Run optimizer",
                                    id="opt-run-btn",
                                    type="button",
                                    n_clicks=0,
                                    className="btn-primary-custom",
                                ),
                                className="control-group",
                            ),
                        ],
                        className="opt-filters",
                    ),
                ],
                className="opt-controls",
            ),
            # Results
            dcc.Loading(
                id="opt-loading",
                type="circle",
                delay_show=250,
                overlay_style=_LOADING_OVERLAY,
                children=html.Div(id="opt-results", children=_empty_state()),
            ),
        ],
        className="page",
    )


@callback(
    Output("opt-budget-label", "children"),
    Input("opt-budget", "value"),
)
def update_budget_label(budget):
    val = 100.0 if budget is None else float(budget)
    return f"Budget · £{val:.1f}m"


@callback(
    Output("opt-results", "children"),
    Input("opt-run-btn", "n_clicks"),
    State("opt-squad-type", "value"),
    State("opt-budget", "value"),
    State("opt-locked", "value"),
    State("opt-excluded", "value"),
    prevent_initial_call=True,
)
def run_optimizer(n_clicks, squad_type, budget=100.0, locked_ids=None, excluded_ids=None):
    if not n_clicks:
        return dash.no_update

    players = get_available_players()
    if players.empty:
        return dbc.Alert(
            "Predictions aren't ready yet. The model needs at least one completed "
            "current-season gameweek of data before the optimizer can run.",
            color="info",
        )

    optimizer = get_optimizer()
    budget_val = 100.0 if budget is None else float(budget)
    locked = [int(pid) for pid in (locked_ids or [])]
    excluded = [int(pid) for pid in (excluded_ids or [])]

    try:
        if squad_type == "xi":
            result = optimizer.select_starting_xi(
                players,
                budget=budget_val,
                locked_ids=locked,
                excluded_ids=excluded,
            )
            squad_df = result.get("xi", result.get("squad"))
            title_extra = f" · Formation: {result.get('formation', '')}"
        elif squad_type == "bench_boost":
            result = optimizer.select_squad(
                players,
                budget=budget_val,
                chip_mode="bench_boost",
                locked_ids=locked,
                excluded_ids=excluded,
            )
            squad_df = result["squad"]
            title_extra = ""
        else:
            result = optimizer.select_squad(
                players,
                budget=budget_val,
                chip_mode="standard",
                locked_ids=locked,
                excluded_ids=excluded,
            )
            squad_df = result["squad"]
            title_extra = ""
    except ValueError as exc:
        return dbc.Alert(
            [html.Span("Error", className="alert-fault-tag"), html.Span(str(exc))],
            color="danger",
        )

    if result["status"] != "Optimal":
        return dbc.Alert(
            "No feasible squad found for these constraints. Try raising the budget or "
            "adjusting locked and excluded players.",
            color="warning",
        )

    captain = result["captain"]
    vice = result["vice_captain"]
    total_cost = float(result["total_cost"])
    pred_total = float(result["predicted_total"])
    starters_df = squad_df[squad_df["is_starter"]] if "is_starter" in squad_df else squad_df
    bench_df = squad_df[~squad_df["is_starter"]] if "is_starter" in squad_df else squad_df.iloc[:0]

    pts_kpi_label = (
        "All 15 + captain (BB)" if squad_type == "bench_boost" else "Starting XI + captain"
    )
    pts_tag_label = "all 15 + captain pts" if squad_type == "bench_boost" else "XI + captain pts"

    summary = html.Div(
        [
            html.Div(
                [
                    html.Div("Total cost", className="kpi-label"),
                    html.Div([f"£{total_cost:.1f}", html.Span("m", className="unit")], className="kpi-value mono"),
                ],
                className="kpi",
            ),
            html.Div(
                [
                    html.Div(pts_kpi_label, className="kpi-label"),
                    html.Div([f"{pred_total:.1f}", html.Span("pts", className="unit")], className="kpi-value mono"),
                ],
                className="kpi",
            ),
            html.Div(
                [
                    html.Div("Captain", className="kpi-label"),
                    html.Div(captain, className="kpi-value serif-val"),
                ],
                className="kpi",
            ),
            html.Div(
                [
                    html.Div("Vice-captain", className="kpi-label"),
                    html.Div(vice, className="kpi-value serif-val"),
                ],
                className="kpi",
            ),
        ],
        className="squad-summary-grid",
    )

    if squad_type == "bench_boost":
        squad_label = "15-man Squad · Bench Boost"
        bench_heading = "Bench · all 15 score on Bench Boost"
    elif squad_type == "xi":
        squad_label = f"Starting XI{title_extra}"
        bench_heading = None
    else:
        squad_label = "15-man Squad"
        bench_heading = "Bench · points excluded from predicted total"

    pitch_children = [build_pitch(starters_df, interactive=False, animate_entrance=True)]
    if not bench_df.empty:
        pitch_children.append(
            build_bench(bench_df, interactive=False, label=bench_heading)
        )

    pitch_and_table = html.Div(
        [
            html.Div(pitch_children, className="opt-pitch-col"),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(squad_label, className="card-title"),
                            html.Span(
                                f"£{total_cost:.1f}m / £{budget_val:.1f}m · {pred_total:.1f} {pts_tag_label}",
                                className="tag",
                            ),
                        ],
                        className="card-hd",
                    ),
                    html.Div(
                        html.Div(_squad_table(squad_df), className="table-scroll"),
                        className="card-body flush",
                    ),
                ],
                className="card",
            ),
        ],
        className="opt-grid",
    )

    return html.Div([summary, pitch_and_table])
