"""
Shared season warming-up placeholder shown whenever a page depends on
predictions or completed current-season gameweeks that do not exist yet.
"""

import dash_bootstrap_components as dbc
from dash import html


def warming_up_alert(context: str = "Predictions", inline: bool = False) -> html.Div:
    card = html.Div(
        [
            html.Div("Season status · Pre-GW 1", className="page-eyebrow"),
            html.H2(f"{context} not ready yet", className="page-title serif"),
            dbc.Alert(
                [
                    html.Strong(f"{context} are warming up. "),
                    "The model needs at least one completed current-season gameweek "
                    "of data before it can predict reliably. Check back once GW 1 "
                    "results are in.",
                ],
                color="info",
                className="alert-info",
            ),
        ],
        className="card card-body empty-state-card",
    )
    if inline:
        return card
    return html.Div(card, className="page")
