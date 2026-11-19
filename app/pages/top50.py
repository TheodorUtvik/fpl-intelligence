"""
Top 50 page: sortable, searchable leaderboard of predicted scorers.
Includes a GW selector to browse live predictions and saved historical snapshots.
"""

from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, callback, dcc, html

from app.components.club_badge import render_club_badge
from app.components.warming_up import warming_up_alert
from app.data_loader import (
    get_latest_gw,
    get_players_with_predictions,
    get_predict_gw,
    get_prediction_history_gws,
    get_team_horizon,
    load_predictions_for_gw,
    predictions_available,
)

dash.register_page(__name__, path="/top50", name="Top 50")

POS_OPTIONS = [
    {"label": "All positions", "value": "ALL"},
    {"label": "GKP",           "value": "GKP"},
    {"label": "DEF",           "value": "DEF"},
    {"label": "MID",           "value": "MID"},
    {"label": "FWD",           "value": "FWD"},
]

SORT_OPTIONS = [
    {"label": "Predicted pts",      "value": "predicted_pts"},
    {"label": "Value (pts / £m)",   "value": "pts_per_million"},
    {"label": "Rolling form (3GW)", "value": "rolling_pts_3gw"},
]

STATUS_LABELS = {
    "d": "Doubtful",
    "i": "Injured",
    "s": "Suspended",
    "u": "Unavailable",
    "n": "Not in squad",
}

LOADING_OVERLAY = {
    "visibility": "visible",
    "opacity": 0.45,
    "transition": "opacity 150ms ease",
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _build_gw_options() -> tuple[list[dict[str, str]], str | None]:
    history_gws = get_prediction_history_gws()
    predict_gw  = get_predict_gw()
    has_live    = predictions_available() and predict_gw > 0

    options: list[dict[str, str]] = []
    if has_live:
        options.append({"label": f"GW {predict_gw} (live)", "value": f"live:{predict_gw}"})

    for gw in sorted(history_gws, reverse=True):
        options.append({"label": f"GW {gw} (saved)", "value": f"saved:{gw}"})

    default_val = options[0]["value"] if options else None
    return options, default_val


def _parse_gw_selection(selected_gw) -> tuple[str, int] | None:
    """
    Parse GW dropdown value into (mode, gw_number) where mode is 'live' or 'saved'.
    Also supports legacy bare int/string inputs for testability.
    """
    if selected_gw is None or selected_gw == "":
        return None
    raw = str(selected_gw).strip()
    if raw.startswith("live:"):
        try:
            return ("live", int(raw.split(":", 1)[1]))
        except ValueError:
            return None
    if raw.startswith("saved:"):
        try:
            return ("saved", int(raw.split(":", 1)[1]))
        except ValueError:
            return None
    try:
        gw = int(raw)
    except ValueError:
        return None
    if gw in get_prediction_history_gws():
        return ("saved", gw)
    return ("live", gw)


def _render_fixture_pills_cell(horizon: list[dict]) -> html.Div:
    try:
        from app.components.fixture_horizon import render_fixture_pills  # noqa: PLC0415
        return render_fixture_pills(horizon, compact=True)
    except ImportError:
        return html.Div([], className="fix-horizon")


def _status_badge(status: str | None) -> html.Span | None:
    if not status or status == "a":
        return None
    label = STATUS_LABELS.get(status, status.upper())
    css_code = status if status in ("d", "i", "s", "u") else "u"
    return html.Span(label, className=f"status-pill status-{css_code}")


# ── Layout (dynamic so GW options never go stale) ────────────────────────────

def layout():
    gw_options, default_gw = _build_gw_options()

    if not gw_options:
        return warming_up_alert("Top 50 leaderboard")

    return html.Div(
        [
            # Page header
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("Analysis · Leaderboard", className="page-eyebrow"),
                            html.H1("Top 50 Players", className="page-title serif"),
                            html.P(id="top50-subtitle", className="page-desc"),
                        ]
                    ),
                ],
                className="page-head",
            ),

            # Filters + live search
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("Gameweek", className="control-label"),
                            dbc.Select(
                                id="top50-gw-select",
                                options=gw_options,
                                value=default_gw,
                            ),
                        ],
                        className="control-group",
                    ),
                    html.Div(
                        [
                            html.Div("Position", className="control-label"),
                            dbc.Select(
                                id="top50-pos-filter",
                                options=POS_OPTIONS,
                                value="ALL",
                            ),
                        ],
                        className="control-group",
                    ),
                    html.Div(
                        [
                            html.Div("Sort by", className="control-label"),
                            dbc.Select(
                                id="top50-sort",
                                options=SORT_OPTIONS,
                                value="predicted_pts",
                            ),
                        ],
                        className="control-group",
                    ),
                    html.Div(
                        [
                            html.Div("Search", className="control-label"),
                            dcc.Input(
                                id="top50-search",
                                type="search",
                                value="",
                                placeholder="Player or club...",
                                debounce=0.2,
                                className="form-control",
                            ),
                        ],
                        className="control-group control-search",
                    ),
                ],
                className="controls-bar",
            ),

            # Table card
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(id="top50-card-title", className="card-title"),
                            html.Span("click player name to drill in", className="tag"),
                        ],
                        className="card-hd",
                    ),
                    dcc.Loading(
                        html.Div(id="top50-table", className="card-body flush"),
                        delay_show=250,
                        overlay_style=LOADING_OVERLAY,
                    ),
                ],
                className="card",
            ),
        ],
        className="page",
    )


# ── Callback ─────────────────────────────────────────────────────────────────

@callback(
    Output("top50-table",      "children"),
    Output("top50-subtitle",   "children"),
    Output("top50-card-title", "children"),
    Input("top50-gw-select",   "value"),
    Input("top50-pos-filter",  "value"),
    Input("top50-sort",        "value"),
    Input("top50-search",      "value"),
)
def update_table(selected_gw, pos_filter, sort_col, search_query=""):
    parsed = _parse_gw_selection(selected_gw)
    if parsed is None:
        return (
            dbc.Alert("Select a gameweek to view player predictions.", color="info"),
            "",
            "Predicted scorers",
        )

    mode, gw_num = parsed
    latest_gw  = get_latest_gw()
    predict_gw = get_predict_gw()

    if mode == "live":
        if not predictions_available():
            return (
                warming_up_alert("Top 50 leaderboard", inline=True),
                "Season warming up · waiting for GW 1 data",
                "Predicted scorers",
            )
        df = get_players_with_predictions()
        if df.empty:
            return (
                warming_up_alert("Top 50 leaderboard", inline=True),
                "",
                "Predicted scorers",
            )
        if "prediction_available" in df.columns:
            forecasted = df[df["prediction_available"].astype(bool)]
            if not forecasted.empty:
                df = forecasted
        display_gw = predict_gw or gw_num
        subtitle   = f"Predicting GW {display_gw} · based on GW {min(latest_gw, 38)} data"
        card_title = f"Predicted scorers · GW {display_gw}"
    else:
        try:
            df = load_predictions_for_gw(gw_num)
        except FileNotFoundError:
            return (
                dbc.Alert(f"No saved prediction snapshot found for GW {gw_num}.", color="warning"),
                "",
                f"Predicted scorers · GW {gw_num}",
            )
        display_gw = gw_num
        data_gw    = max(gw_num - 1, 1)
        subtitle   = f"GW {gw_num} predictions (saved snapshot) · based on GW {data_gw} data"
        card_title = f"Predicted scorers · GW {gw_num} (saved)"

    pos_clean = pos_filter or "ALL"
    if pos_clean != "ALL" and "position" in df.columns:
        df = df[df["position"] == pos_clean]

    query = (search_query or "").strip().lower()
    if query:
        name_mask = (
            df["web_name"].fillna("").astype(str).str.lower().str.contains(query, regex=False)
            if "web_name" in df.columns
            else pd.Series(False, index=df.index)
        )
        team_mask = (
            df["team_name"].fillna("").astype(str).str.lower().str.contains(query, regex=False)
            if "team_name" in df.columns
            else pd.Series(False, index=df.index)
        )
        df = df[name_mask | team_mask]

    if df.empty:
        return (
            html.Div(
                dbc.Alert("No players match your current filters.", color="secondary"),
                className="card-body",
            ),
            subtitle,
            card_title,
        )

    sort_clean = sort_col if sort_col in df.columns else "predicted_pts"
    df = df.sort_values(sort_clean, ascending=False).head(50).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))

    horizon_map = get_team_horizon(n_gws=3, start_gw=display_gw)

    rows = []
    for _, row in df.iterrows():
        pos    = row.get("position", "") or ""
        xg     = float(row.get("rolling_xg_3gw", 0) or 0)
        xa     = float(row.get("rolling_xa_3gw", 0) or 0)
        own    = float(row.get("ownership_pct", 0) or 0)
        form   = float(row.get("rolling_pts_3gw", 0) or 0)
        ppm    = row.get("pts_per_million", None)
        cost   = float(row.get("now_cost", 0) or 0)
        status = row.get("status", "a")
        team_id = int(row["team"]) if pd.notna(row.get("team")) else None
        team_horizon = horizon_map.get(team_id, []) if team_id is not None else []

        player_children: list = [
            dcc.Link(
                row["web_name"],
                href=f"/player/{int(row['player_id'])}",
                className="player-link",
            )
        ]
        badge = _status_badge(status)
        if badge is not None:
            player_children.extend([" ", badge])

        rows.append(
            html.Tr(
                [
                    html.Td(int(row["rank"]), className="mono rank-num"),
                    html.Td(html.Div(player_children, className="player-cell")),
                    html.Td(html.Span(pos, className=f"pos-pill pos-{pos}") if pos else "-"),
                    html.Td(render_club_badge(row.get("team_name", ""))),
                    html.Td(_render_fixture_pills_cell(team_horizon)),
                    html.Td(f"£{cost:.1f}m", className="right mono text-muted"),
                    html.Td(
                        f'{row["predicted_pts"]:.2f}',
                        className="right mono text-accent cell-strong",
                    ),
                    html.Td(
                        f"{ppm:.2f}" if ppm is not None and pd.notna(ppm) else "-",
                        className="right mono",
                    ),
                    html.Td(f"{form:.2f}", className="right mono"),
                    html.Td(f"{xg:.2f}",   className="right mono"),
                    html.Td(f"{xa:.2f}",   className="right mono"),
                    html.Td(f"{own:.1f}%", className="right mono"),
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
                        html.Th("Next 3"),
                        html.Th("Cost",      className="right"),
                        html.Th("Pred. pts", className="right"),
                        html.Th("pts / £m",  className="right"),
                        html.Th("Form 3GW",  className="right"),
                        html.Th("xG 3GW",    className="right"),
                        html.Th("xA 3GW",    className="right"),
                        html.Th("Owned",     className="right"),
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        className="data",
    )

    return html.Div(table, className="table-scroll"), subtitle, card_title
