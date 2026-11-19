"""Shared HTML/CSS pitch and bench components for Optimizer and My Team."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
from dash import html

_ROW_Y_PCT = {"FWD": 13, "MID": 38, "DEF": 63, "GKP": 86}
_POS_ROWS = ("GKP", "DEF", "MID", "FWD")
_WARN_STATUSES = {"i", "d", "s", "u", "n"}
_STATUS_TEXT = {
    "d": "doubtful",
    "i": "injured",
    "s": "suspended",
    "u": "unavailable",
    "n": "unavailable",
}


def row_xs_pct(n: int) -> list[float]:
    """Return n evenly spaced x positions as percentages of pitch width."""
    if n <= 0:
        return []
    if n == 1:
        return [50.0]
    margins = {
        2: (25.0, 75.0),
        3: (18.0, 82.0),
        4: (12.0, 88.0),
        5: (8.0, 92.0),
    }
    lo, hi = margins.get(n, (8.0, 92.0))
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


def _as_records(players: pd.DataFrame | Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(players, pd.DataFrame):
        if players.empty:
            return []
        return players.to_dict("records")
    return [dict(p) for p in players]


def _truncate_name(name: Any, max_len: int = 11) -> str:
    text = str(name or "")
    return text if len(text) <= max_len else text[: max_len - 1] + "."


def _token_aria_label(
    name: str,
    pos: str,
    tcode: str,
    pts: float,
    *,
    is_cap: bool = False,
    is_vc: bool = False,
    status: str = "a",
    slot_label: str | None = None,
) -> str:
    parts = [name, pos]
    if tcode:
        parts.append(tcode)
    if slot_label:
        parts.append(slot_label)
    parts.append(f"{pts:.1f} predicted points")
    if is_cap:
        parts.append("captain")
    elif is_vc:
        parts.append("vice-captain")
    if status in _STATUS_TEXT:
        parts.append(_STATUS_TEXT[status])
    return ", ".join(parts)


def build_pitch(
    starters_df: pd.DataFrame | Sequence[dict[str, Any]],
    *,
    interactive: bool = False,
    selected_pid: int | None = None,
    animate_entrance: bool = True,
    highlight_pids: set[int] | None = None,
) -> html.Div:
    """Render starting XI on the HTML/CSS pitch.

    Supports both Optimizer (non-interactive, staggered entrance) and My Team
    (interactive buttons, optional static render without re-cascade, and `.is-new`
    arrival highlight for transferred-in players).
    """
    records = _as_records(starters_df)
    highlighted = {int(pid) for pid in (highlight_pids or set())}
    selected = int(selected_pid) if selected_pid is not None else None

    tokens: list[Any] = []
    idx = 0

    for pos in _POS_ROWS:
        group = [p for p in records if p.get("position") == pos]
        n = len(group)
        if not n:
            continue

        xs = row_xs_pct(n)
        y_pct = _ROW_Y_PCT[pos]

        for i, p in enumerate(group):
            pid = int(p.get("player_id", idx))
            name = str(p.get("web_name", ""))
            pts = float(p.get("predicted_pts", 0.0) or 0.0)
            tcode = str(p.get("team_name", ""))[:3].upper()
            is_cap = bool(p.get("is_captain", False))
            is_vc = bool(p.get("is_vice_captain", False))
            status = str(p.get("status", "a") or "a").lower()
            disp = _truncate_name(name)

            delay = 80 + idx * 90
            idx += 1

            jersey_cls = f"player-jersey pos-{pos}"
            if is_cap:
                jersey_cls += " captain"
            elif is_vc:
                jersey_cls += " vice"

            cls_parts = ["pitch-player"]
            if animate_entrance:
                cls_parts.append("enter")
            if interactive:
                cls_parts.append("mt-player")
                if selected is not None and pid == selected:
                    cls_parts.append("mt-selected")
                if status in _WARN_STATUSES:
                    cls_parts.append("mt-status-warn")
            if pid in highlighted:
                cls_parts.append("is-new")
            token_cls = " ".join(cls_parts)

            style: dict[str, str] = {
                "left": f"{xs[i]}%",
                "top": f"{y_pct}%",
            }
            if animate_entrance:
                style["animationDelay"] = f"{delay}ms"
                style["animationFillMode"] = "both"
            else:
                style["opacity"] = "1"

            children = [
                html.Div(tcode, className=jersey_cls),
                html.Div(disp, className="player-name"),
                html.Div(f"{pts:.1f}", className="player-pts"),
            ]

            if interactive:
                is_selected = selected is not None and pid == selected
                aria_label = _token_aria_label(
                    name, pos, tcode, pts, is_cap=is_cap, is_vc=is_vc, status=status
                )
                tokens.append(
                    html.Button(
                        children,
                        id={"type": "mt-token", "index": pid},
                        type="button",
                        className=token_cls,
                        style=style,
                        n_clicks=0,
                        role="button",
                        tabIndex="0",
                        **{
                            "data-pid": str(pid),
                            "aria-label": aria_label,
                            "aria-pressed": "true" if is_selected else "false",
                        },
                    )
                )
            else:
                tokens.append(
                    html.Div(
                        children,
                        className=token_cls,
                        style=style,
                    )
                )

    lines = html.Div([
        html.Div(className="pl-border"),
        html.Div(className="pl-halfway"),
        html.Div(className="pl-circle"),
        html.Div(className="pl-pen-top"),
        html.Div(className="pl-pen-bot"),
    ])
    return html.Div([lines, *tokens], className="pitch-wrap")


def _bench_slot_label(pos: str, bench_order: Any) -> str:
    if pos == "GKP":
        return "GK"
    try:
        order = int(bench_order)
        if order >= 2:
            return f"Bench {order - 1}"
    except (TypeError, ValueError):
        pass
    return pos


def build_bench(
    bench_df: pd.DataFrame | Sequence[dict[str, Any]],
    *,
    interactive: bool = False,
    selected_pid: int | None = None,
    highlight_pids: set[int] | None = None,
    label: str | None = None,
) -> html.Div:
    """Render substitutes in priority order below the pitch."""
    records = _as_records(bench_df)
    records.sort(
        key=lambda p: (
            int(p["bench_order"]) if p.get("bench_order") is not None else 99,
            int(p.get("player_id", 0)),
        )
    )
    highlighted = {int(pid) for pid in (highlight_pids or set())}
    selected = int(selected_pid) if selected_pid is not None else None

    tokens: list[Any] = []
    for idx, p in enumerate(records):
        pid = int(p.get("player_id", idx))
        name = str(p.get("web_name", ""))
        pts = float(p.get("predicted_pts", 0.0) or 0.0)
        pos = str(p.get("position", ""))
        tcode = str(p.get("team_name", ""))[:3].upper()
        status = str(p.get("status", "a") or "a").lower()
        disp = _truncate_name(name)
        slot_label = _bench_slot_label(pos, p.get("bench_order"))

        cls_parts = ["mt-bench-token"]
        if interactive:
            if selected is not None and pid == selected:
                cls_parts.append("mt-selected")
            if status in _WARN_STATUSES:
                cls_parts.append("mt-status-warn")
        if pid in highlighted:
            cls_parts.append("is-new")
        token_cls = " ".join(cls_parts)

        children = [
            html.Div(slot_label, className="mt-pos-label"),
            html.Div(tcode, className=f"player-jersey pos-{pos}"),
            html.Div(disp, className="player-name"),
            html.Div(f"{pts:.1f}", className="player-pts"),
        ]

        if interactive:
            is_selected = selected is not None and pid == selected
            aria_label = _token_aria_label(
                name, pos, tcode, pts, status=status, slot_label=slot_label
            )
            tokens.append(
                html.Button(
                    children,
                    id={"type": "mt-token", "index": pid},
                    type="button",
                    className=token_cls,
                    n_clicks=0,
                    role="button",
                    tabIndex="0",
                    **{
                        "data-pid": str(pid),
                        "aria-label": aria_label,
                        "aria-pressed": "true" if is_selected else "false",
                    },
                )
            )
        else:
            tokens.append(html.Div(children, className=token_cls))

    bench_heading = (
        label
        if label is not None
        else ("Bench" if interactive else "Bench · points excluded from predicted total")
    )
    return html.Div(
        [
            html.Div(bench_heading, className="bench-label"),
            html.Div(tokens, className="bench-strip"),
        ],
        className="bench-wrap",
    )
