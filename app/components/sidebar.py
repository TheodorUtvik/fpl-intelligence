"""
Sidebar navigation component.
Uses dcc.Link for true SPA navigation; active state is managed via clientside callback in app.py.
"""

from dash import dcc, html

from app.data_loader import get_latest_gw, get_predict_gw

# Map from pathname to (section, page_label)
BREADCRUMBS: dict[str, tuple[str, str]] = {
    "/":          ("Analysis", "Overview"),
    "/top50":     ("Analysis", "Top 50"),
    "/optimizer": ("Actions",  "Optimizer"),
    "/my-team":   ("Actions",  "My Team"),
    "/results":   ("History",  "GW Results"),
}


def sidebar_brand_sub_text(latest_gw: int, predict_gw: int) -> str:
    if latest_gw <= 0 or predict_gw <= 0:
        return "Season warming up"
    return f"GW {min(predict_gw, 38)} · predicting"


def sidebar_gw_meta_text(latest_gw: int) -> str:
    if latest_gw <= 0:
        return "Pre-GW 1"
    return f"GW {min(latest_gw, 38)}"


def _nav_link(label: str, href: str, link_id: str, shortcut: str) -> dcc.Link:
    return dcc.Link(
        [
            html.Span(label),
            html.Span(shortcut, className="kbd", **{"aria-hidden": "true"}),
        ],
        href=href,
        className="nav-item",
        id=link_id,
    )


def build_sidebar() -> html.Aside:
    latest_gw  = get_latest_gw()
    predict_gw = get_predict_gw()

    return html.Aside(
        [
            # Brand
            html.Div(
                [
                    html.Div(
                        [
                            html.Span(className="dot", **{"aria-hidden": "true"}),
                            "FPL.INTEL",
                        ],
                        className="brand-mark",
                    ),
                    html.Div(
                        sidebar_brand_sub_text(latest_gw, predict_gw),
                        id="sidebar-brand-sub",
                        className="brand-sub",
                    ),
                ],
                className="sidebar-brand",
            ),

            # Analysis section
            html.Div("Analysis", className="sidebar-section"),
            html.Nav(
                [
                    _nav_link("Overview", "/",      "nav-home",  "1"),
                    _nav_link("Top 50",   "/top50", "nav-top50", "2"),
                ],
                className="sidebar-nav",
                **{"aria-label": "Analysis views"},
            ),

            # Actions section
            html.Div("Actions", className="sidebar-section"),
            html.Nav(
                [
                    _nav_link("Optimizer", "/optimizer", "nav-optimizer", "3"),
                    _nav_link("My Team",   "/my-team",   "nav-my-team",   "4"),
                ],
                className="sidebar-nav",
                **{"aria-label": "Squad tools"},
            ),

            # History section
            html.Div("History", className="sidebar-section"),
            html.Nav(
                [
                    _nav_link("GW Results", "/results", "nav-results", "5"),
                ],
                className="sidebar-nav",
                **{"aria-label": "Historical results"},
            ),

            # Footer
            html.Div(
                [
                    html.Div(
                        [
                            html.Span("model"),
                            html.Span("XGBoost"),
                        ],
                        className="sidebar-meta",
                    ),
                    html.Div(
                        [
                            html.Span("GW data"),
                            html.Span(
                                sidebar_gw_meta_text(latest_gw),
                                id="sidebar-gw-meta",
                            ),
                        ],
                        className="sidebar-meta",
                    ),
                    html.Button(
                        "◑ Dark",
                        id="theme-toggle",
                        className="theme-toggle",
                        n_clicks=0,
                        **{"aria-label": "Toggle colour theme"},
                    ),
                ],
                className="sidebar-foot",
            ),
        ],
        className="sidebar",
    )
