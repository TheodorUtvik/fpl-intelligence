"""
FPL Intelligence Dash application entry point.
"""

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, html

from app.components.sidebar import (
    BREADCRUMBS,
    build_sidebar,
    sidebar_brand_sub_text,
    sidebar_gw_meta_text,
)
from app.data_loader import get_latest_gw, get_predict_gw, load_fpl_players
from app.db import init_db

init_db()

app = dash.Dash(
    __name__,
    use_pages=True,
    title="FPL Intelligence",
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    suppress_callback_exceptions=True,
)

# Preconnect Google Fonts + zero-FOUC theme bootstrap before first paint
app.index_string = """<!DOCTYPE html>
<html lang="en">
    <head>
        {%metas%}
        <title>{%title%}</title>
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400..700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
        <script>
        (function() {
            try {
                var saved = localStorage.getItem('fpl-theme');
                var theme = (saved === 'dark' || saved === 'light')
                    ? saved
                    : (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
                document.documentElement.setAttribute('data-theme', theme);
                document.documentElement.style.colorScheme = theme;
            } catch (e) {
                document.documentElement.setAttribute('data-theme', 'light');
                document.documentElement.style.colorScheme = 'light';
            }
        })();
        </script>
        {%favicon%}
        {%css%}
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""

server = app.server  # expose Flask server for Gunicorn


def _resolve_breadcrumb(pathname: str | None) -> tuple[str | None, str]:
    path = (pathname or "/").rstrip("/") or "/"
    if path in BREADCRUMBS:
        return BREADCRUMBS[path]

    if path.startswith("/player/"):
        raw_id = path.split("/", 2)[2].strip("/")
        label = f"Player {raw_id}" if raw_id else "Player"
        try:
            pid = int(raw_id)
            fpl = load_fpl_players()
            if not fpl.empty and "id" in fpl.columns:
                match = fpl[fpl["id"] == pid]
                if not match.empty and "web_name" in match.columns:
                    label = str(match.iloc[0]["web_name"])
        except (ValueError, TypeError):
            pass
        return ("Analysis", label)

    return (None, "Not found")


def _build_breadcrumb_children(pathname: str | None) -> list:
    section, page = _resolve_breadcrumb(pathname)
    parts: list = [html.Span("FPL Intelligence")]
    if section:
        parts += [
            html.Span(" / ", className="sep"),
            html.Span(section),
        ]
    parts += [
        html.Span(" / ", className="sep"),
        html.Span(page, className="cur"),
    ]
    return parts


def _topbar_status_chip_text(latest_gw: int) -> str:
    if latest_gw <= 0:
        return "Season warming up"
    return f"GW {min(latest_gw, 38)} data"


def _topbar_predict_label_text(latest_gw: int, predict_gw: int) -> str:
    if latest_gw <= 0 or predict_gw <= 0:
        return "Pre-GW 1"
    return f"predicting GW {min(predict_gw, 38)}"


def _build_topbar() -> html.Header:
    latest_gw  = get_latest_gw()
    predict_gw = get_predict_gw()
    return html.Header(
        [
            html.Div(
                _build_breadcrumb_children("/"),
                id="topbar-breadcrumb",
                className="breadcrumb",
            ),
            html.Div(
                [
                    html.Div(
                        _topbar_status_chip_text(latest_gw),
                        id="topbar-status-chip",
                        className="status-chip",
                    ),
                    html.Span(
                        _topbar_predict_label_text(latest_gw, predict_gw),
                        id="topbar-predict-label",
                    ),
                    html.Button(
                        "◑ Dark",
                        id="mobile-theme-toggle",
                        className="theme-toggle mobile-theme-toggle",
                        n_clicks=0,
                        **{"aria-label": "Toggle colour theme"},
                    ),
                ],
                className="topbar-right",
            ),
        ],
        id="topbar",
        className="topbar",
    )


app.layout = html.Div(
    [
        html.Div(
            [
                # Sidebar: active state managed by clientside callback
                build_sidebar(),

                # Main area: sticky topbar sits directly inside .main + routed page content
                html.Main(
                    [
                        _build_topbar(),
                        dash.page_container,
                    ],
                    className="main",
                ),
            ],
            className="app",
        ),
    ],
    id="app-root",
)


# ── Active nav-item highlighting ─────────────────────────────────────────────
app.clientside_callback(
    """
    function(pathname) {
        const p = pathname || '/';
        let best = null;
        if (p === '/') {
            best = 'nav-home';
        } else if (p === '/top50' || p.startsWith('/top50/') || p.startsWith('/player/')) {
            best = 'nav-top50';
        } else if (p === '/optimizer' || p.startsWith('/optimizer/')) {
            best = 'nav-optimizer';
        } else if (p === '/my-team' || p.startsWith('/my-team/')) {
            best = 'nav-my-team';
        } else if (p === '/results' || p.startsWith('/results/')) {
            best = 'nav-results';
        }
        const ids = ['nav-home', 'nav-top50', 'nav-optimizer', 'nav-my-team', 'nav-results'];
        return ids.map(id => id === best ? 'nav-item active' : 'nav-item');
    }
    """,
    [
        Output("nav-home",      "className"),
        Output("nav-top50",     "className"),
        Output("nav-optimizer", "className"),
        Output("nav-my-team",   "className"),
        Output("nav-results",   "className"),
    ],
    Input("_pages_location", "pathname"),
)


# ── Topbar breadcrumbs & live GW metadata ────────────────────────────────────
@app.callback(
    Output("topbar-breadcrumb",    "children"),
    Output("topbar-status-chip",   "children"),
    Output("topbar-predict-label", "children"),
    Output("sidebar-brand-sub",    "children"),
    Output("sidebar-gw-meta",      "children"),
    Input("_pages_location", "pathname"),
)
def update_topbar(pathname):
    latest_gw  = get_latest_gw()
    predict_gw = get_predict_gw()
    return (
        _build_breadcrumb_children(pathname),
        _topbar_status_chip_text(latest_gw),
        _topbar_predict_label_text(latest_gw, predict_gw),
        sidebar_brand_sub_text(latest_gw, predict_gw),
        sidebar_gw_meta_text(latest_gw),
    )


# ── Theme toggle (sidebar + mobile topbar) ───────────────────────────────────
app.clientside_callback(
    """
    function(sidebarClicks, mobileClicks) {
        const root = document.documentElement;
        const cur  = root.dataset.theme || root.getAttribute('data-theme') || 'light';
        if (!sidebarClicks && !mobileClicks) {
            const initLabel = cur === 'dark' ? '☀ Light' : '◑ Dark';
            return [initLabel, initLabel];
        }
        const next = cur === 'dark' ? 'light' : 'dark';
        root.classList.add('theme-transitioning');
        root.dataset.theme = next;
        root.style.colorScheme = next;
        try {
            localStorage.setItem('fpl-theme', next);
        } catch (e) {}
        if (window.fplSyncPlotlyTheme) {
            window.fplSyncPlotlyTheme(next);
        }
        window.setTimeout(function() {
            root.classList.remove('theme-transitioning');
        }, 180);
        const label = next === 'dark' ? '☀ Light' : '◑ Dark';
        return [label, label];
    }
    """,
    [
        Output("theme-toggle",        "children"),
        Output("mobile-theme-toggle", "children"),
    ],
    [
        Input("theme-toggle",        "n_clicks"),
        Input("mobile-theme-toggle", "n_clicks"),
    ],
)


if __name__ == "__main__":
    app.run(debug=True)
