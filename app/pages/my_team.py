"""
app/pages/my_team.py

My Team: interactive pitch with click-to-replace suggestions and local plan tracking.

Architecture:
  - render_pitch    fires on mt-refresh      -> stable; no re-cascade on edits
  - render_panel    fires on mt-selected, mt-refresh, mt-pending-xfer, search/filter
  - mt_interactions.js uses 0ms dash_clientside.set_props (no polling interval)
  - single writer per dcc.Store (mt-selected, mt-refresh, mt-pending-xfer, mt-xfer-open)
"""
from __future__ import annotations

from collections import Counter

import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, dcc, html

from app import team_manager as tm
from app.components.club_badge import render_club_badge
from app.components.pitch import build_bench, build_pitch
from app.data_loader import (
    get_current_prediction_gw,
    get_optimizer,
    get_players_with_predictions,
    load_fixtures,
    load_teams,
)

dash.register_page(__name__, path="/my-team", name="My Team")

POS_ORDER = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}

_LOADING_OVERLAY = {
    "visibility": "visible",
    "opacity": 0.45,
    "transition": "opacity 150ms ease",
}

_STATUS_PILLS = {
    "d": ("Doubtful", "status-pill status-d"),
    "i": ("Injured", "status-pill status-i"),
    "s": ("Suspended", "status-pill status-s"),
    "u": ("Unavailable", "status-pill status-u"),
    "n": ("Unavailable", "status-pill status-u"),
}


def _action(label, action, index=0, disabled=False):
    return html.Button(
        label,
        id={"type": "mt-action", "action": action, "index": index},
        type="button",
        n_clicks=0,
        disabled=disabled,
        className="btn-secondary-custom",
    )


def _pattern_clicked(input_index: int) -> bool:
    """Guard the exact dynamic input: another button may retain old clicks."""
    trigger = dash.ctx.triggered_id
    if not isinstance(trigger, dict):
        return False
    inputs = dash.ctx.inputs_list
    if input_index >= len(inputs):
        return False
    return any(
        item["id"] == trigger and bool(item.get("value"))
        for item in inputs[input_index]
    )


def _delta_class(value: float) -> str:
    if value > 0.05:
        return "text-good mt-delta-good"
    if value < -0.05:
        return "text-bad mt-delta-bad"
    return "text-muted diff-mid"


def _status_pill(status: str | None):
    code = str(status or "a").lower()
    if code not in _STATUS_PILLS:
        return None
    label, cls = _STATUS_PILLS[code]
    return html.Span(label, className=cls)


def _fault_alert(message: str, *, dismissable: bool = True) -> dbc.Alert:
    return dbc.Alert(
        [html.Span("Error", className="alert-fault-tag"), html.Span(str(message))],
        color="danger",
        dismissable=dismissable,
        className="mt-toast is-bad",
    )


def _is_price_drop_error(err: str) -> bool:
    return err.startswith("Saved selling prices exceed")


def _is_deadline_error(err: str) -> bool:
    return err.startswith("This plan's gameweek deadline has passed")


def _get_team_horizons() -> tuple[dict[int, list[dict]], object | None]:
    """Optionally load 3-GW fixture horizon pills when fixture_horizon is available."""
    try:
        from app.components.fixture_horizon import compute_team_horizon, render_fixture_pills

        start_gw = get_current_prediction_gw()
        if not start_gw:
            return {}, None
        fixtures_df = load_fixtures()
        teams_df = load_teams()
        if fixtures_df.empty or teams_df.empty:
            return {}, None
        return compute_team_horizon(fixtures_df, teams_df, start_gw, n_gws=3), render_fixture_pills
    except Exception:
        return {}, None


def _enrich(team: dict | None) -> list[dict]:
    if not team or not team.get("players"):
        return []
    df = get_players_with_predictions()
    pool = df.set_index("player_id").to_dict("index") if not df.empty else {}
    enriched = []
    for p in team["players"]:
        pid = int(p["player_id"])
        meta = pool.get(pid, {})
        enriched.append({
            "web_name": f"Player #{pid}",
            "position": "MID",
            "team": 0,
            "team_name": "UNK",
            "now_cost": float(p.get("selling_price", 0.0) or 0.0),
            "predicted_pts": 0.0,
            "status": "u",
            "prediction_available": False,
            **meta,
            **p,
        })
    return enriched


def _legal_swap(players: list[dict], bench_pid: int, xi_pid: int) -> bool:
    starters = [p for p in players if p["bench_order"] is None and p["player_id"] != xi_pid]
    starters += [p for p in players if p["player_id"] == bench_pid]
    counts = Counter(p["position"] for p in starters)
    return (
        len(starters) == 11
        and counts["GKP"] == 1
        and 3 <= counts["DEF"] <= 5
        and 2 <= counts["MID"] <= 5
        and 1 <= counts["FWD"] <= 3
    )


def _replacement_candidates(team, selected, search="", flagged=False, limit=30):
    players = _enrich(team)
    owned = {p["player_id"] for p in players}
    clubs = Counter(p["team"] for p in players if p["player_id"] != selected["player_id"])
    weight = (1 + bool(selected.get("is_captain"))) if selected["bench_order"] is None else 0
    baseline = {p["player_id"]: p for p in (team.get("baseline") or {}).get("players", [])}
    sale = (
        baseline[selected["player_id"]]["selling_price"]
        if selected["player_id"] in baseline
        else selected.get("purchase_price", selected["selling_price"])
    )
    query = (search or "").strip().casefold()
    candidates = []
    for row in get_players_with_predictions().to_dict("records"):
        if row["player_id"] in owned or row["position"] != selected["position"] or clubs[row["team"]] >= 3:
            continue
        if not flagged and row.get("status") != "a":
            continue
        if query and query not in (str(row.get("web_name", "")) + " " + str(row.get("team_name", ""))).casefold():
            continue
        price = baseline[row["player_id"]]["selling_price"] if row["player_id"] in baseline else row["now_cost"]
        delta = round(float(price) - float(sale), 1)
        if baseline:
            future_ids = (owned - {selected["player_id"]}) | {row["player_id"]}
            future_hits = (
                0
                if team["wildcard"]
                else 4 * max(0, len(set(baseline) - future_ids) - team["initial_free_transfers"])
            )
            hit = future_hits - team["hit_points"]
        else:
            hit = 0 if team["wildcard"] or team["free_transfers"] else 4
        candidates.append({
            **row,
            "cost_delta": delta,
            "affordable": delta <= team["bank"] + 1e-8,
            "pts_delta": weight * (float(row["predicted_pts"]) - float(selected.get("predicted_pts", 0))) - hit,
        })
    ranked = sorted(
        candidates,
        key=lambda r: (not r["affordable"], -r["pts_delta"], r["now_cost"], r["player_id"]),
    )
    return ranked[:limit] if limit is not None else ranked


def _finance_controls(team, players, *, force_open: bool = False):
    rows = [
        html.Tr([
            html.Td(p["web_name"]),
            html.Td(render_club_badge(p.get("team_name", ""))),
            html.Td(f"£{p['now_cost']:.1f}m", className="right mono"),
            html.Td(
                dcc.Input(
                    id={"type": "mt-sale-price", "index": p["player_id"]},
                    type="number",
                    min=0.1,
                    max=p["now_cost"],
                    step=0.1,
                    value=min(float(p["selling_price"]), float(p["now_cost"])),
                    className="form-control no-spinner mt-number",
                )
            ),
        ])
        for p in players
    ]
    return html.Details(
        [
            html.Summary(
                "Confirm squad and finances"
                + (" · verified" if team["finances_confirmed"] else " · required before transfers")
            ),
            html.P(
                "The public API supplies the last deadline squad, not your private current selling prices. "
                "Check the squad against FPL, enter the current bank and free transfers before this plan, "
                "and copy each exact selling price. Initial prices are market estimates.",
                className="page-desc",
            ),
            html.Div(
                [
                    html.Label([
                        "Bank (£m)",
                        dcc.Input(
                            id={"type": "mt-finance", "field": "bank"},
                            type="number",
                            min=0,
                            step=0.1,
                            value=team["bank"],
                            className="form-control no-spinner",
                        ),
                    ]),
                    html.Label([
                        "Free transfers before plan",
                        dcc.Input(
                            id={"type": "mt-finance", "field": "ft"},
                            type="number",
                            min=0,
                            max=5,
                            step=1,
                            value=team["initial_free_transfers"],
                            className="form-control no-spinner",
                        ),
                    ]),
                ],
                className="setup-controls",
            ),
            html.Div(
                html.Table(
                    [
                        html.Thead(
                            html.Tr([
                                html.Th("Player"),
                                html.Th("Club"),
                                html.Th("Market", className="right"),
                                html.Th("Your selling price (£m)"),
                            ])
                        ),
                        html.Tbody(rows),
                    ],
                    className="data",
                ),
                className="table-scroll mt-table-scroll",
            ),
            dcc.Checklist(
                id={"type": "mt-finance", "field": "checked"},
                options=[{
                    "label": " I checked the current squad, bank, free transfers and every selling price in FPL",
                    "value": "yes",
                }],
                value=[],
            ),
            _action("Save confirmed finances", "finance", disabled=bool(team["transfers_made"])),
            html.P(
                "Revert the plan before changing its starting finances."
                if team["transfers_made"]
                else "Changes here affect only your local plan.",
                className="page-desc",
            ),
        ],
        open=force_open or not team["finances_confirmed"],
        className="mt-finances",
    )


def _render_confirm_bar(pending: dict) -> html.Div:
    hit = int(pending.get("hit", 0))
    if hit > 0:
        hit_node = html.Span(f"-{hit} pts hit", className="mono text-bad mt-delta-bad")
    elif hit < 0:
        hit_node = html.Span(f"+{abs(hit)} pts refunded", className="mono text-good mt-delta-good")
    else:
        hit_node = html.Span("Free transfer", className="mono text-good mt-delta-good")

    return html.Div(
        [
            html.Div(
                [
                    html.Div("Confirm local transfer", className="card-title"),
                    html.Div(
                        [
                            html.Strong(pending["out_name"]),
                            html.Span(f" (£{pending['out_sale']:.1f}m) -> ", className="mono text-muted"),
                            html.Strong(pending["in_name"]),
                            html.Span(f" (£{pending['cost']:.1f}m)", className="mono text-muted"),
                        ],
                        className="mt-confirm-pair",
                    ),
                    html.Div(
                        [
                            html.Span(f"Bank after: £{pending['bank_after']:.1f}m", className="mono"),
                            html.Span(" · ", className="text-muted"),
                            hit_node,
                        ],
                        className="mt-confirm-meta",
                    ),
                ],
                className="mt-confirm-copy",
            ),
            html.Div(
                [
                    html.Button(
                        "Confirm transfer",
                        id={"type": "mt-confirm-xfer", "index": pending["in"]},
                        type="button",
                        n_clicks=0,
                        className="btn-primary-custom",
                    ),
                    html.Button(
                        "Cancel",
                        id={"type": "mt-cancel-xfer", "index": pending["in"]},
                        type="button",
                        n_clicks=0,
                        className="btn-ghost",
                    ),
                ],
                className="mt-actions",
            ),
        ],
        className="mt-confirm-bar",
    )


layout = html.Div(
    [
        dcc.Store(id="mt-selected", data=None),
        dcc.Store(id="mt-click-relay", data=None),
        dcc.Store(id="mt-close-relay", data=None),
        dcc.Store(id="mt-refresh", data=0),
        dcc.Store(id="mt-version", data=None),
        dcc.Store(id="mt-prev-squad", data=None),
        dcc.Store(id="mt-pending-xfer", data=None),
        dcc.Store(id="mt-xfer-open", data=False),
        html.Div(id="mt-js-dummy", hidden=True),
        html.Div(
            [
                html.Div([
                    html.Div("Actions · My Team", className="page-eyebrow"),
                    html.H1("My Team", className="page-title serif"),
                    html.P(
                        "Plan your real squad, lineup and wildcard. All changes stay in this app; "
                        "submit your final choices in FPL.",
                        className="page-desc",
                    ),
                ]),
            ],
            className="page-head",
        ),
        dbc.Alert(
            "Shared demo workspace: saved plans use a single local SQLite database visible to anyone "
            "using this instance. All edits stay local; submit final transfers in FPL.",
            color="info",
            className="mt-demo-banner",
        ),
        dcc.Loading(
            id="mt-import-loading",
            type="circle",
            delay_show=250,
            overlay_style=_LOADING_OVERLAY,
            children=html.Div([
                html.Div(id="mt-notice"),
                html.Div(id="mt-action-message"),
                html.Div(id="mt-stage-message"),
            ]),
        ),
        html.Details(
            [
                html.Summary("Import or replace squad"),
                html.P(
                    "Imports your most recent locked deadline squad from the public FPL API "
                    "(pre-deadline transfers made in FPL stay private until the next GW deadline locks). "
                    "A failed import keeps your existing plan.",
                    className="page-desc",
                ),
                html.Div(
                    [
                        html.Label([
                            "FPL team ID",
                            dcc.Input(
                                id="mt-team-id",
                                type="number",
                                min=1,
                                step=1,
                                value=None,
                                placeholder="e.g. 123456",
                                className="form-control no-spinner mt-team-id-input",
                            ),
                        ]),
                        html.Label([
                            "Free transfers",
                            dcc.Input(
                                id="mt-import-ft",
                                type="number",
                                min=0,
                                max=5,
                                step=1,
                                value=1,
                                className="form-control no-spinner",
                            ),
                        ]),
                        html.Button(
                            "Import team",
                            id="mt-import-btn",
                            type="button",
                            n_clicks=0,
                            className="btn-primary-custom",
                        ),
                    ],
                    className="setup-controls",
                ),
            ],
            id="mt-import-details",
            open=False,
            className="mt-finances",
        ),
        html.Div(
            [
                html.Div(id="mt-kpis", className="kpi-grid"),
                html.Div(id="mt-controls"),
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.H3("Player changes", className="card-title"),
                                        dcc.Input(
                                            id="mt-player-search",
                                            placeholder="Search replacements by name or club",
                                            debounce=0.2,
                                            type="text",
                                            className="form-control",
                                        ),
                                        dcc.Checklist(
                                            id="mt-include-flagged",
                                            options=[{"label": " Include flagged players", "value": "yes"}],
                                            value=[],
                                        ),
                                        html.Button(
                                            "Close selection",
                                            id="mt-close-btn",
                                            type="button",
                                            n_clicks=0,
                                            className="btn-secondary-custom",
                                        ),
                                    ],
                                    className="card-body",
                                ),
                                html.Div(id="mt-panel"),
                            ],
                            className="card mt-selection-card",
                        ),
                        html.Div(id="mt-pitch"),
                    ],
                    className="mt-team-grid",
                ),
                html.Div(
                    [
                        html.Button(
                            "Best transfers",
                            id="mt-best-btn",
                            type="button",
                            n_clicks=0,
                            className="btn-secondary-custom",
                        ),
                        dcc.Loading(
                            id="mt-best-loading",
                            type="circle",
                            delay_show=250,
                            overlay_style=_LOADING_OVERLAY,
                            children=html.Div(id="mt-best-results"),
                        ),
                    ],
                    id="mt-best-section",
                ),
            ],
            id="mt-workspace",
            style={"display": "none"},
        ),
    ],
    className="page",
)


@callback(
    Output("mt-notice", "children"),
    Output("mt-kpis", "children"),
    Output("mt-controls", "children"),
    Output("mt-pitch", "children"),
    Output("mt-version", "data"),
    Output("mt-import-details", "open"),
    Output("mt-prev-squad", "data"),
    Output("mt-workspace", "style"),
    Input("mt-refresh", "data"),
    State("mt-prev-squad", "data"),
    State("mt-selected", "data"),
)
def render_pitch(_, prev_squad=None, selected_pid=None):
    team = tm.load_team()
    if not team:
        return (
            dbc.Alert("Import your current FPL team to begin.", color="info"),
            [],
            [],
            [],
            None,
            True,
            None,
            {"display": "none"},
        )

    errors = team.get("validation_errors") or []
    price_drop_only = bool(errors) and all(_is_price_drop_error(e) for e in errors)
    deadline_recoverable = bool(errors) and all(
        _is_deadline_error(e) or _is_price_drop_error(e) for e in errors
    )
    has_15_players = len(team.get("players") or []) == 15

    if errors and not (has_15_players and (price_drop_only or deadline_recoverable)):
        message = "Saved squad needs a fresh import: " + " ".join(errors)
        return (
            dbc.Alert(message, color="warning"),
            [],
            [],
            [],
            team.get("revision"),
            True,
            None,
            {"display": "none"},
        )

    players = _enrich(team)
    starters = sorted(
        [p for p in players if p["bench_order"] is None],
        key=lambda p: (POS_ORDER.get(p["position"], 9), p.get("id", p["player_id"])),
    )
    bench = sorted(
        [p for p in players if p["bench_order"] is not None],
        key=lambda p: p["bench_order"],
    )

    curr_ids = {int(p["player_id"]) for p in players}
    animate_entrance = prev_squad is None
    if prev_squad is not None:
        prev_ids = {int(pid) for pid in (prev_squad.get("pids") or [])}
        highlight_pids = curr_ids - prev_ids
    else:
        highlight_pids = None

    kpis = [
        html.Div(
            [html.Div(label, className="kpi-label"), html.Div(value, className="kpi-value mono")],
            className="kpi",
        )
        for label, value in [
            ("Bank", f"£{team['bank']:.1f}m"),
            ("Free transfers", str(team["free_transfers"])),
            ("Starting XI + captain", f"{team['gross_expected_pts']:.1f} pts"),
            ("After hits", f"{team['expected_pts']:.1f} pts"),
        ]
    ]

    pitch_nodes = [
        build_pitch(
            starters,
            interactive=not (errors and not price_drop_only),
            selected_pid=selected_pid if not errors else None,
            animate_entrance=animate_entrance,
            highlight_pids=highlight_pids,
        ),
        build_bench(
            bench,
            interactive=not (errors and not price_drop_only),
            selected_pid=selected_pid if not errors else None,
            highlight_pids=highlight_pids,
        ),
    ]

    if price_drop_only:
        notice = dbc.Alert(
            "Market prices fell below one or more saved selling prices. "
            "Revert your plan to clamp dropped prices, or save updated selling prices below.",
            color="warning",
        )
        controls = html.Div([
            html.Div([_action("Revert plan", "restore")], className="mt-actions"),
            _finance_controls(team, players, force_open=True),
        ])
        return (
            notice,
            kpis,
            controls,
            pitch_nodes,
            team["revision"],
            False,
            {"pids": sorted(curr_ids)},
            {"display": "block"},
        )

    if deadline_recoverable:
        notice = dbc.Alert(
            f"Team {team['fpl_team_id']} · GW {team['plan_gw']} deadline has passed. "
            "Viewing your saved squad in read-only mode; reimport above to load your latest live FPL squad.",
            color="warning",
        )
        controls = html.Div(
            html.P(
                "This plan's deadline passed. Reimport your live FPL team above to continue planning.",
                className="page-desc",
            )
        )
        return (
            notice,
            kpis,
            controls,
            pitch_nodes,
            team["revision"],
            True,
            {"pids": sorted(curr_ids)},
            {"display": "block"},
        )

    base_notice = (
        f"Team {team['fpl_team_id']} · {team['season']} · public GW {team['imported_gw']} "
        f"deadline squad · planning GW {team['plan_gw']}."
    )
    if team.get("predictions_stale"):
        notice = dbc.Alert(
            f"{base_notice} Live squad imported ahead of local GW {team.get('prediction_gw')} "
            "predictions; forecasts will refresh once the current gameweek finishes.",
            color="info",
        )
    else:
        notice = dbc.Alert(
            f"{base_notice} Verify any changes made since that deadline against FPL.",
            color="info",
        )

    outfield = [p for p in bench if p["position"] != "GKP"]
    options = [{"label": p["web_name"], "value": str(p["player_id"])} for p in outfield]
    impact_val = float(team.get("impact", 0.0))
    controls = html.Div([
        html.P(
            [
                f"{'Wildcard' if team['wildcard'] else 'Normal'} plan · "
                f"{team['transfers_made']} transfers · {team['hit_points']} hit points · ",
                html.Span(f"{impact_val:+.1f} pts", className=f"mono {_delta_class(impact_val)}"),
                " versus imported lineup",
            ],
            className="page-desc",
        ),
        html.Div(
            [
                _action("Disable wildcard" if team["wildcard"] else "Enable wildcard", "wildcard"),
                _action("Undo last change", "undo", disabled=not team["history_count"]),
                _action("Revert plan", "restore"),
            ],
            className="mt-actions",
        ),
        html.Div(
            [
                *[
                    html.Label([
                        f"Bench priority {i + 1}",
                        dbc.Select(
                            id={"type": "mt-bench-order", "slot": i},
                            options=options,
                            value=str(p["player_id"]),
                            className="form-select",
                        ),
                    ])
                    for i, p in enumerate(outfield)
                ],
                _action("Save bench order", "bench"),
            ],
            className="mt-bench-controls",
        ),
        _finance_controls(team, players),
    ])
    return (
        notice,
        kpis,
        controls,
        pitch_nodes,
        team["revision"],
        False,
        {"pids": sorted(curr_ids)},
        {"display": "block"},
    )


@callback(
    Output("mt-panel", "children"),
    Input("mt-selected", "data"),
    Input("mt-refresh", "data"),
    Input("mt-player-search", "value"),
    Input("mt-include-flagged", "value"),
    Input("mt-pending-xfer", "data"),
)
def render_panel(pid, _, search, flagged, pending=None):
    team = tm.load_team()
    if not team or team["validation_errors"] or pid is None:
        return html.Div(
            "Select a player on the pitch or bench to replace them, set captaincy or change the lineup.",
            className="card-body panel-placeholder",
        )
    players = _enrich(team)
    selected = next((p for p in players if p["player_id"] == int(pid)), None)
    if not selected:
        return html.Div("Select a player from your current squad.", className="card-body panel-placeholder")

    horizons, render_pills = _get_team_horizons()
    candidates = _replacement_candidates(team, selected, search, "yes" in (flagged or []))
    rows = []
    for p in candidates:
        disabled = not team["finances_confirmed"] or not p["affordable"]
        label = (
            "Confirm finances"
            if not team["finances_confirmed"]
            else "Over budget"
            if not p["affordable"]
            else "Apply"
        )
        pill = _status_pill(p.get("status"))
        team_meta = [html.Span(p.get("team_name", ""))]
        if pill is not None:
            team_meta.append(pill)
        if render_pills is not None and p.get("team") in horizons:
            team_meta.append(render_pills(horizons[p["team"]], compact=True))

        pts_delta = float(p["pts_delta"])
        rows.append(
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(p["web_name"], className="sugg-name"),
                            html.Div(team_meta, className="sugg-team"),
                        ],
                        className="sugg-info",
                    ),
                    html.Div(f"£{p['now_cost']:.1f}m", className="sugg-cost mono"),
                    html.Div(
                        f"{p['predicted_pts']:.1f}" if p.get("prediction_available", True) else "No forecast",
                        className="sugg-pts mono",
                    ),
                    html.Div(f"{p['cost_delta']:+.1f}m", className="sugg-delta mono"),
                    html.Div(f"{pts_delta:+.1f}", className=f"sugg-delta mono {_delta_class(pts_delta)}"),
                    html.Button(
                        label,
                        id={"type": "mt-apply-btn", "index": p["player_id"]},
                        type="button",
                        n_clicks=0,
                        disabled=disabled,
                        className="btn-apply",
                    ),
                ],
                className="sugg-row",
            )
        )

    role = []
    if selected["bench_order"] is None:
        role = [
            _action("Make captain", "captain", pid, bool(selected["is_captain"])),
            _action("Make vice-captain", "vice", pid, bool(selected["is_vice_captain"])),
        ]
    swaps = []
    for other in players:
        if (other["bench_order"] is None) == (selected["bench_order"] is None):
            continue
        bench_pid, xi_pid = (
            (selected["player_id"], other["player_id"])
            if selected["bench_order"] is not None
            else (other["player_id"], selected["player_id"])
        )
        if _legal_swap(players, bench_pid, xi_pid):
            swaps.append(_action(f"Swap with {other['web_name']}", "swap", other["player_id"]))

    confirm_bar = (
        [_render_confirm_bar(pending)]
        if isinstance(pending, dict) and pending.get("out") == int(pid)
        else []
    )

    selected_pill = _status_pill(selected.get("status"))
    header_meta = [
        f"{selected['position']} · selling £{selected['selling_price']:.1f}m · bank £{team['bank']:.1f}m"
    ]
    if selected_pill is not None:
        header_meta.extend([" · ", selected_pill])

    return html.Div(
        [
            html.H3(selected["web_name"], className="card-title"),
            html.P(header_meta, className="page-desc"),
            html.Div(role, className="mt-actions"),
            html.Div(swaps, className="mt-actions"),
            *confirm_bar,
            html.P(
                "Replacement impact counts your starting XI and doubles the captain, after any additional hit. "
                "Bench points do not contribute. Prices use confirmed selling values.",
                className="page-desc",
            ),
            html.Div(
                [
                    html.Span("Player / club"),
                    html.Span("Buy"),
                    html.Span("Forecast"),
                    html.Span("Spend"),
                    html.Span("Net Δ"),
                    html.Span("Action"),
                ],
                className="sugg-row mt-sugg-head",
            ),
            *(rows or [html.P("No eligible replacements match this search.", className="page-desc")]),
        ],
        className="card-body",
    )


@callback(
    Output("mt-pending-xfer", "data"),
    Output("mt-stage-message", "children"),
    Input({"type": "mt-apply-btn", "index": ALL}, "n_clicks"),
    Input({"type": "mt-cancel-xfer", "index": ALL}, "n_clicks"),
    Input("mt-selected", "data"),
    Input("mt-refresh", "data"),
    State("mt-version", "data"),
    prevent_initial_call=True,
)
def stage_transfer(apply_clicks, cancel_clicks, pid, _refresh, version):
    trigger = dash.ctx.triggered_id
    if trigger in ("mt-selected", "mt-refresh"):
        return None, ""
    if isinstance(trigger, dict) and trigger.get("type") == "mt-cancel-xfer":
        if not _pattern_clicked(1):
            return dash.no_update, dash.no_update
        return None, ""
    if not _pattern_clicked(0):
        return dash.no_update, dash.no_update
    try:
        team = tm.load_team()
        if team is None:
            raise ValueError("Import a team before transferring.")
        if pid is None:
            raise ValueError("Select a player to replace first.")
        if team["revision"] != version:
            raise ValueError("Your squad changed. Select a player again.")
        if not team["finances_confirmed"] or team["validation_errors"]:
            raise ValueError("Confirm your current squad and finances before transferring.")
        outgoing = next(p for p in _enrich(team) if p["player_id"] == int(pid))
        incoming = get_players_with_predictions().set_index("player_id").loc[int(trigger["index"])]
        candidates = _replacement_candidates(team, outgoing, flagged=True, limit=None)
        candidate = next((p for p in candidates if p["player_id"] == int(incoming.name)), None)
        if not candidate or not candidate["affordable"]:
            raise ValueError("This transfer exceeds your confirmed budget.")
        baseline_map = {p["player_id"]: p for p in (team.get("baseline") or {}).get("players", [])}
        baseline_ids = set(baseline_map)
        final_ids = ({p["player_id"] for p in team["players"]} - {int(pid)}) | {int(incoming.name)}
        future_hits = (
            0
            if team["wildcard"]
            else 4 * max(0, len(baseline_ids - final_ids) - team["initial_free_transfers"])
        )
        hit = future_hits - team["hit_points"]
        out_sale = float(
            baseline_map[int(pid)]["selling_price"]
            if int(pid) in baseline_map
            else outgoing.get("purchase_price", outgoing["selling_price"])
        )
        in_cost = float(incoming["now_cost"])
        bank_after = round(float(team["bank"]) - float(candidate["cost_delta"]), 1)
        pending = {
            "out": int(pid),
            "in": int(incoming.name),
            "out_name": str(outgoing["web_name"]),
            "in_name": str(incoming["web_name"]),
            "out_sale": out_sale,
            "cost": in_cost,
            "bank_after": max(0.0, bank_after),
            "hit": int(hit),
            "revision": version,
        }
        return pending, ""
    except (ValueError, KeyError, StopIteration, TypeError) as error:
        return None, _fault_alert(str(error))


@callback(
    Output("mt-refresh", "data"),
    Output("mt-action-message", "children"),
    Input("mt-import-btn", "n_clicks"),
    Input({"type": "mt-action", "action": ALL, "index": ALL}, "n_clicks"),
    Input({"type": "mt-confirm-xfer", "index": ALL}, "n_clicks"),
    State("mt-team-id", "value"),
    State("mt-import-ft", "value"),
    State("mt-pending-xfer", "data"),
    State("mt-selected", "data"),
    State("mt-version", "data"),
    State("mt-refresh", "data"),
    State({"type": "mt-finance", "field": ALL}, "id"),
    State({"type": "mt-finance", "field": ALL}, "value"),
    State({"type": "mt-sale-price", "index": ALL}, "id"),
    State({"type": "mt-sale-price", "index": ALL}, "value"),
    State({"type": "mt-bench-order", "slot": ALL}, "id"),
    State({"type": "mt-bench-order", "slot": ALL}, "value"),
    prevent_initial_call=True,
)
def mutate_team(
    import_clicks,
    action_clicks,
    confirm_clicks,
    team_id,
    ft,
    pending,
    pid,
    version,
    refresh,
    finance_ids,
    finance_values,
    sale_ids,
    sale_values,
    order_ids,
    order_values,
):
    trigger = dash.ctx.triggered_id
    if trigger == "mt-import-btn" and not import_clicks:
        return dash.no_update, dash.no_update
    if isinstance(trigger, dict):
        if trigger.get("type") == "mt-action" and not _pattern_clicked(1):
            return dash.no_update, dash.no_update
        if trigger.get("type") == "mt-confirm-xfer" and not _pattern_clicked(2):
            return dash.no_update, dash.no_update
    try:
        if trigger == "mt-import-btn":
            tm.import_team_from_fpl(team_id, ft)
            message = "Imported the latest public deadline squad. Confirm its current ownership and finances below."
        elif isinstance(trigger, dict) and trigger.get("type") == "mt-confirm-xfer":
            if not pending:
                raise ValueError("No transfer is pending.")
            tm.apply_transfer(pending["out"], pending["in"], pending["cost"], expected_revision=pending["revision"])
            message = f"Transfer saved in your local plan ({pending.get('out_name', '')} -> {pending.get('in_name', '')})."
        elif isinstance(trigger, dict) and trigger.get("type") == "mt-action":
            action = trigger["action"]
            team = tm.load_team()
            if team is None:
                raise ValueError("Import a team before making changes.")
            kwargs = {"expected_revision": version}
            if action == "wildcard":
                tm.set_wildcard(not team["wildcard"], **kwargs)
            elif action == "undo":
                tm.undo_last_action(**kwargs)
            elif action == "restore":
                tm.restore_original_squad(**kwargs)
            elif action == "finance":
                values = {i["field"]: v for i, v in zip(finance_ids, finance_values)}
                if "yes" not in (values.get("checked") or []):
                    raise ValueError("Check your current squad and all finances in FPL, then tick the confirmation box.")
                prices = {int(i["index"]): v for i, v in zip(sale_ids, sale_values)}
                # Omit wildcard so saving finances never bakes transient wildcard into baseline.
                tm.configure_plan(values.get("bank"), values.get("ft"), prices, **kwargs)
            elif action == "bench":
                ordered = [int(v) for _, v in sorted(zip(order_ids, order_values), key=lambda x: x[0]["slot"])]
                tm.set_bench_order(ordered, **kwargs)
            elif action in ("captain", "vice"):
                captain = next(p["player_id"] for p in team["players"] if p["is_captain"])
                vice = next(p["player_id"] for p in team["players"] if p["is_vice_captain"])
                target = int(trigger["index"])
                if action == "captain":
                    captain, vice = target, captain if target == vice else vice
                else:
                    captain, vice = vice if target == captain else captain, target
                tm.set_captaincy(captain, vice, **kwargs)
            elif action == "swap":
                if pid is None:
                    raise ValueError("Select a player to swap first.")
                selected = next(p for p in team["players"] if p["player_id"] == int(pid))
                other = int(trigger["index"])
                bench_pid, xi_pid = (int(pid), other) if selected["bench_order"] is not None else (other, int(pid))
                tm.swap_positions(bench_pid, xi_pid, **kwargs)
            else:
                raise ValueError("Unknown squad action.")
            message = "Plan updated. Undo last change restores the complete previous state."
        else:
            return dash.no_update, dash.no_update
        return (refresh or 0) + 1, dbc.Alert(message, color="success", dismissable=True, className="mt-toast")
    except Exception as error:
        # Preserve mt-refresh as no_update on errors so typed inputs and open panels are never wiped.
        return dash.no_update, _fault_alert(str(error))


@callback(
    Output("mt-selected", "data"),
    Input("mt-click-relay", "data"),
    Input("mt-close-relay", "data"),
    Input("mt-refresh", "data"),
    State("mt-selected", "data"),
    prevent_initial_call=True,
)
def update_selected(click, _close, _refresh, current_selected=None):
    trigger = dash.ctx.triggered_id
    if trigger == "mt-click-relay" and isinstance(click, dict):
        raw_pid = click.get("pid")
        if raw_pid is None:
            raw_pid = click.get("player_id")
        if raw_pid is None:
            return dash.no_update
        pid = int(raw_pid)
        if current_selected is not None and int(current_selected) == pid:
            return dash.no_update
        return pid
    if trigger in ("mt-close-relay", "mt-refresh"):
        if current_selected is None:
            return dash.no_update
        return None
    return dash.no_update


@callback(
    Output("mt-player-search", "value"),
    Output("mt-include-flagged", "value"),
    Input("mt-selected", "data"),
    prevent_initial_call=True,
)
def reset_panel_filters(_selected_pid):
    return "", []


dash.clientside_callback(
    """
    function(pid) {
        document.querySelectorAll('#mt-pitch [data-pid]').forEach(function(el) {
            var active = pid !== null && pid !== undefined && Number(el.dataset.pid) === Number(pid);
            el.classList.toggle('mt-selected', active);
            el.setAttribute('aria-pressed', active ? 'true' : 'false');
        });
        return '';
    }
    """,
    Output("mt-js-dummy", "children"),
    Input("mt-selected", "data"),
)


@callback(
    Output("mt-xfer-open", "data"),
    Output("mt-best-btn", "children"),
    Input("mt-best-btn", "n_clicks"),
    State("mt-xfer-open", "data"),
    prevent_initial_call=True,
)
def toggle_transfers(n, opened):
    if not n:
        return dash.no_update, dash.no_update
    next_open = not bool(opened)
    return next_open, ("Hide recommendations" if next_open else "Best transfers")


@callback(
    Output("mt-best-results", "children"),
    Input("mt-xfer-open", "data"),
    Input("mt-refresh", "data"),
)
def render_transfers(opened, _):
    if not opened:
        return []
    team = tm.load_team()
    if not team or team["validation_errors"] or not team["finances_confirmed"]:
        return dbc.Alert(
            "Import and confirm the current squad and finances before requesting transfer advice.",
            color="warning",
        )
    players = team["players"]
    try:
        recs = get_optimizer().recommend_transfers(
            [p["player_id"] for p in players],
            get_players_with_predictions(),
            bank=team["bank"],
            free_transfers=team["free_transfers"],
            current_players=players,
            selling_prices={p["player_id"]: p["selling_price"] for p in players},
            wildcard=team["wildcard"],
            starter_ids=[p["player_id"] for p in players if p["bench_order"] is None],
            captain_id=next(p["player_id"] for p in players if p["is_captain"]),
            vice_captain_id=next(p["player_id"] for p in players if p["is_vice_captain"]),
            baseline_players=(team.get("baseline") or {}).get("players"),
            initial_free_transfers=team.get("initial_free_transfers"),
        )
    except ValueError as error:
        return _fault_alert(str(error), dismissable=False)

    if not recs:
        return dbc.Alert(
            "No eligible transfers found within your confirmed budget and club limits.",
            color="info",
        )

    positive = [r for r in recs if float(r.get("net_gain", 0)) > 0]
    if not positive:
        return dbc.Alert(
            "No transfer improves your expected points after hits this gameweek. "
            "Rolling a free transfer is projected to be better.",
            color="info",
        )

    rows = []
    for r in positive:
        gross = float(r["gross_gain"])
        net = float(r["net_gain"])
        hit = int(r["hit"])
        if hit == 0:
            hit_text, hit_cls = "Free", "right mono text-good mt-delta-good"
        elif hit > 0:
            hit_text, hit_cls = f"-{hit}", "right mono text-bad mt-delta-bad"
        else:
            hit_text, hit_cls = f"+{abs(hit)}", "right mono text-good mt-delta-good"
        rows.append(
            html.Tr([
                html.Td(", ".join(r["transfers_out"])),
                html.Td(", ".join(r["transfers_in"])),
                html.Td(f"{gross:+.2f}", className=f"right mono {_delta_class(gross)}"),
                html.Td(hit_text, className=hit_cls),
                html.Td(f"{net:+.2f}", className=f"right mono {_delta_class(net)}"),
                html.Td(f"{r['cost_change']:+.1f}", className="right mono"),
            ])
        )

    return html.Div(
        [
            html.P(
                "Best one or two replacements for your current lineup. Gain counts XI and captain points "
                "after hits; bench predictions are excluded. Recommendations refresh after every plan change.",
                className="page-desc",
            ),
            html.Div(
                html.Table(
                    [
                        html.Thead(
                            html.Tr([
                                html.Th("Out"),
                                html.Th("In"),
                                html.Th("Gross Δ", className="right"),
                                html.Th("Hit", className="right"),
                                html.Th("Net Δ", className="right"),
                                html.Th("Spend (£m)", className="right"),
                            ])
                        ),
                        html.Tbody(rows),
                    ],
                    className="data",
                ),
                className="table-scroll mt-table-scroll",
            ),
        ],
        className="card-body",
    )
