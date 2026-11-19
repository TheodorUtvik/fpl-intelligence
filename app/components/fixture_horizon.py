"""Multi-gameweek fixture horizon computation and pill rendering.

Computes upcoming Single, Blank (BGW), and Double (DGW) gameweek schedules
per Premier League club and renders compact, color-coded FDR pills using CSS
classes from ``app/assets/custom.css`` (no inline hex colors or em-dashes).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from dash import html

_MAX_GW = 38


def _parse_fdr(val: Any) -> int:
    try:
        if val is None or pd.isna(val):
            return 3
        fdr = int(round(float(val)))
        return min(max(fdr, 1), 5)
    except (TypeError, ValueError):
        return 3


def compute_team_horizon(
    fixtures_df: pd.DataFrame,
    teams_df: pd.DataFrame,
    start_gw: int,
    n_gws: int = 3,
) -> dict[int, list[dict[str, Any]]]:
    """Compute the upcoming ``n_gws`` fixture schedule for every club.

    Parameters
    ----------
    fixtures_df : pd.DataFrame
        Raw fixtures table with ``event``, ``team_h``, ``team_a``, and optional
        ``team_h_difficulty``, ``team_a_difficulty``, ``kickoff_time``.
    teams_df : pd.DataFrame
        Teams lookup table with ``id`` and ``short_name`` (or ``name``).
    start_gw : int
        First gameweek to include (1-indexed, capped at GW 38).
    n_gws : int, optional
        Number of consecutive gameweeks to inspect (default 3).

    Returns
    -------
    dict[int, list[dict[str, Any]]]
        Mapping ``team_id -> [{"gw": int, "matches": [{"opp": str, "is_home": bool, "fdr": int}]}]``.
        Returns ``{}`` when inputs are empty or ``start_gw`` is out of season range.
    """
    if (
        start_gw < 1
        or start_gw > _MAX_GW
        or n_gws <= 0
        or fixtures_df is None
        or teams_df is None
        or fixtures_df.empty
        or teams_df.empty
    ):
        return {}

    if "id" not in teams_df.columns:
        return {}
    if not {"event", "team_h", "team_a"}.issubset(fixtures_df.columns):
        return {}

    end_gw_exclusive = min(start_gw + n_gws, _MAX_GW + 1)
    gws = list(range(start_gw, end_gw_exclusive))
    if not gws:
        return {}
    gw_set = set(gws)

    id_to_short: dict[int, str] = {}
    for _, row in teams_df.iterrows():
        raw_id = row.get("id")
        if raw_id is None or pd.isna(raw_id):
            continue
        tid = int(raw_id)
        short = row.get("short_name")
        if short is None or pd.isna(short) or not str(short).strip():
            name = row.get("name")
            short = str(name)[:3].upper() if name is not None and not pd.isna(name) else str(tid)
        id_to_short[tid] = str(short).strip().upper()

    if not id_to_short:
        return {}

    window = fixtures_df.copy()
    window["_event_num"] = pd.to_numeric(window["event"], errors="coerce")
    window = window[window["_event_num"].isin(gw_set)].copy()
    if "kickoff_time" in window.columns and not window.empty:
        window["_kickoff_sort"] = pd.to_datetime(window["kickoff_time"], utc=True, errors="coerce")
        window = window.sort_values(["_event_num", "_kickoff_sort"], na_position="last")

    # Pre-index matches by (team_id, gw) in one linear pass over the window.
    by_team_gw: dict[tuple[int, int], list[dict[str, Any]]] = {}
    has_h_diff = "team_h_difficulty" in window.columns
    has_a_diff = "team_a_difficulty" in window.columns

    for _, fix in window.iterrows():
        gw = int(fix["_event_num"])
        raw_h = fix.get("team_h")
        raw_a = fix.get("team_a")
        if raw_h is None or raw_a is None or pd.isna(raw_h) or pd.isna(raw_a):
            continue
        team_h = int(raw_h)
        team_a = int(raw_a)
        h_fdr = _parse_fdr(fix["team_h_difficulty"]) if has_h_diff else 3
        a_fdr = _parse_fdr(fix["team_a_difficulty"]) if has_a_diff else 3

        by_team_gw.setdefault((team_h, gw), []).append(
            {
                "opp": id_to_short.get(team_a, str(team_a)),
                "is_home": True,
                "fdr": h_fdr,
            }
        )
        by_team_gw.setdefault((team_a, gw), []).append(
            {
                "opp": id_to_short.get(team_h, str(team_h)),
                "is_home": False,
                "fdr": a_fdr,
            }
        )

    horizon: dict[int, list[dict[str, Any]]] = {}
    for tid in id_to_short:
        horizon[tid] = [
            {"gw": gw, "matches": list(by_team_gw.get((tid, gw), []))}
            for gw in gws
        ]
    return horizon


def render_fixture_pills(
    horizon: list[dict[str, Any]] | None,
    compact: bool = True,
) -> html.Div:
    """Render a club's multi-gameweek fixture horizon as FDR-colored pills.

    Parameters
    ----------
    horizon : list[dict[str, Any]] | None
        List of ``{"gw": int, "matches": [{"opp", "is_home", "fdr"}]}`` dicts
        as produced by :func:`compute_team_horizon`.
    compact : bool, optional
        When True (default), omits the ``GW{n}`` prefix inside each pill and
        uses concise labels (``BGW``, ``ARS (H)``, ``ARS/BOU``). When False,
        prefixes each pill with ``GW{n}``.

    Returns
    -------
    html.Div
        ``html.Div`` with class ``fix-horizon`` containing one pill per GW.
    """
    if not horizon:
        return html.Div([], className="fix-horizon")

    pills: list[html.Span] = []
    for entry in horizon:
        gw = entry.get("gw", "?")
        matches = entry.get("matches") or []

        if len(matches) == 0:
            text = "BGW" if compact else f"GW{gw} BGW"
            title = f"GW {gw}: Blank gameweek"
            cls = "fdr fdr-bgw"
        elif len(matches) == 1:
            match = matches[0]
            opp = str(match.get("opp", "TBD"))
            is_home = bool(match.get("is_home", False))
            venue_short = "H" if is_home else "A"
            venue_long = "Home" if is_home else "Away"
            fdr = _parse_fdr(match.get("fdr", 3))
            text = f"{opp} ({venue_short})" if compact else f"GW{gw} {opp} ({venue_short})"
            title = f"GW {gw}: {opp} ({venue_long}), FDR {fdr}"
            cls = f"fdr fdr-{fdr}"
        else:
            if compact:
                text = "/".join(str(m.get("opp", "TBD")) for m in matches)
            else:
                parts = [
                    f"{m.get('opp', 'TBD')} ({'H' if m.get('is_home') else 'A'})"
                    for m in matches
                ]
                text = f"GW{gw} " + "/".join(parts)
            detail = ", ".join(
                f"{m.get('opp', 'TBD')} ({'H' if m.get('is_home') else 'A'}, FDR {_parse_fdr(m.get('fdr', 3))})"
                for m in matches
            )
            multi_label = "Double" if len(matches) == 2 else f"{len(matches)} fixtures"
            title = f"GW {gw} {multi_label}: {detail}"
            cls = "fdr fdr-dgw"

        pills.append(html.Span(text, className=cls, title=title))

    return html.Div(pills, className="fix-horizon")
