"""Validated, transactional, persistent planning state for My Team.

Public picks are historical. Exact selling prices, bank and FT must be
confirmed before planning transfers; purchase prices are unknown at import.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

import requests

from app.db import get_conn, get_default_user_id

_FPL_PICKS_URL = "https://fantasy.premierleague.com/api/entry/{team_id}/event/{gw}/picks/"
_FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
_MAX_PER_TEAM = 3
_PLAYER_FIELDS = ("player_id", "purchase_price", "selling_price", "is_captain", "is_vice_captain", "bench_order")
_META_FIELDS = (
    "season", "imported_gw", "plan_gw", "imported_at", "plan_deadline",
    "active_chip", "wildcard", "transfers_made", "initial_free_transfers",
    "finances_confirmed", "fpl_team_id",
)


def _uid(user_id):
    return get_default_user_id() if user_id is None else user_id


def _tenths(value, label="Amount") -> int:
    try:
        amount = Decimal(str(value)) * 10
        if not amount.is_finite() or amount != amount.to_integral_value() or amount < 0:
            raise ValueError
        return int(amount)
    except (ValueError, TypeError, InvalidOperation):
        raise ValueError(f"{label} must be a nonnegative amount in £0.1m increments.") from None


def _ft(value):
    if isinstance(value, bool):
        raise ValueError("Free transfers must be an integer from 0 to 5.")
    try:
        result = int(value)
        if result != float(value) or not 0 <= result <= 5:
            raise ValueError
        return result
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Free transfers must be an integer from 0 to 5.") from None


def _canonical_players():
    from app.data_loader import load_fpl_players
    df = load_fpl_players()
    if df.empty:
        raise ValueError("Current FPL player metadata is unavailable. Refresh data before planning.")
    return {int(r["id"]): r for r in df.to_dict("records")}


def _planning_context():
    from app.data_loader import get_current_prediction_gw, get_current_season
    season, gw = get_current_season(), get_current_prediction_gw()
    if not season or not 1 <= gw <= 38:
        raise ValueError("Current season or planning gameweek is unavailable. Refresh data before planning.")
    return str(season), int(gw)


def _prediction_map():
    from app.data_loader import get_players_with_predictions
    df = get_players_with_predictions()
    result = {}
    for row in df.to_dict("records"):
        value = float(row.get("predicted_pts", 0) or 0)
        result[int(row["player_id"])] = value if math.isfinite(value) else 0.0
    return result


def _read(conn, user_id):
    rows = conn.execute(
        "SELECT id, player_id, purchase_price, selling_price, is_captain, is_vice_captain, bench_order "
        "FROM teams WHERE user_id=? ORDER BY id",
        (user_id,),
    ).fetchall()
    if not rows:
        return None
    meta = conn.execute("SELECT * FROM team_meta WHERE user_id=?", (user_id,)).fetchone()
    state = dict(meta) if meta else {}
    state["players"] = [dict(r) for r in rows]
    state["bank"] = float(state.pop("bank_balance", 0))
    state["free_transfers"] = int(state.get("free_transfers", 1))
    state["history"] = json.loads(state.pop("history_json", "[]") or "[]")
    state["baseline"] = json.loads(state.pop("baseline_json", "null") or "null")
    for field in ("wildcard", "finances_confirmed"):
        state[field] = bool(state.get(field, False))
    state["transfers_made"] = int(state.get("transfers_made", 0))
    state["initial_free_transfers"] = int(state.get("initial_free_transfers", 1))
    state["revision"] = int(state.get("revision", 0))
    return state


def _snapshot(state):
    return {
        "players": deepcopy(state["players"]),
        "bank": float(state["bank"]),
        "free_transfers": int(state["free_transfers"]),
        **{key: state.get(key) for key in _META_FIELDS},
    }


def _account(state):
    if state.get("baseline"):
        original_ids = {p["player_id"] for p in state["baseline"]["players"]}
        state["transfers_made"] = len(original_ids - {p["player_id"] for p in state["players"]})
    initial, made = state["initial_free_transfers"], state["transfers_made"]
    state["free_transfers"] = initial if state["wildcard"] else max(0, initial - made)
    state["hit_points"] = 0 if state["wildcard"] else 4 * max(0, made - initial)


def _validation_errors(state, catalog=None, context=None):
    errors = []
    try:
        catalog = catalog if catalog is not None else _canonical_players()
        season, gw = context if context is not None else _planning_context()
    except ValueError as exc:
        return [str(exc)]
    if state.get("season") != season:
        errors.append("Saved squad has an unknown or previous season. Reimport your team.")
    plan_gw = state.get("plan_gw")
    # Allow plan_gw >= gw within the same season so live GW imports during
    # matchweek transitions stay usable while local predictions refresh.
    if not plan_gw or not gw <= int(plan_gw) <= 38:
        errors.append("Saved plan belongs to a different gameweek. Reimport your team.")
    if not state.get("imported_gw") or not plan_gw or not 1 <= int(state["imported_gw"]) < int(plan_gw):
        errors.append("Saved squad has no valid historical import gameweek. Reimport your team.")
    deadline = state.get("plan_deadline")
    if deadline:
        try:
            if datetime.fromisoformat(deadline.replace("Z", "+00:00")) <= datetime.now(timezone.utc):
                errors.append(
                    "This plan's gameweek deadline has passed. Reimport your live FPL team to continue planning."
                )
        except (ValueError, TypeError):
            errors.append("Saved plan deadline is invalid. Reimport your team.")
    picks = state["players"]
    ids = [p["player_id"] for p in picks]
    if len(picks) != 15 or len(set(ids)) != 15:
        errors.append("A squad must contain 15 unique players.")
    if any(pid not in catalog for pid in ids):
        errors.append("Saved players are missing from current FPL metadata. Reimport your team.")
        return errors
    if Counter(catalog[pid]["position"] for pid in ids) != Counter({"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}):
        errors.append("Squad requires 2 goalkeepers, 5 defenders, 5 midfielders and 3 forwards.")
    if any(count > _MAX_PER_TEAM for count in Counter(catalog[pid]["team"] for pid in ids).values()):
        errors.append("A squad can contain at most 3 players from one club.")
    starters = [p for p in picks if p.get("bench_order") is None]
    bench = [p for p in picks if p.get("bench_order") is not None]
    formation = Counter(catalog[p["player_id"]]["position"] for p in starters)
    if (
        len(starters) != 11
        or formation["GKP"] != 1
        or not 3 <= formation["DEF"] <= 5
        or not 2 <= formation["MID"] <= 5
        or not 1 <= formation["FWD"] <= 3
    ):
        errors.append("Starting XI must have 1 goalkeeper, 3-5 defenders, 2-5 midfielders and 1-3 forwards.")
    if len(bench) != 4 or {p["bench_order"] for p in bench} != {1, 2, 3, 4}:
        errors.append("The four bench slots must be unique (1-4).")
    elif catalog[next(p for p in bench if p["bench_order"] == 1)["player_id"]]["position"] != "GKP":
        errors.append("The reserve goalkeeper must occupy bench slot 1.")
    captains = [p for p in picks if p.get("is_captain")]
    vice = [p for p in picks if p.get("is_vice_captain")]
    if (
        len(captains) != 1
        or len(vice) != 1
        or captains[0]["player_id"] == vice[0]["player_id"]
        or captains[0].get("bench_order") is not None
        or vice[0].get("bench_order") is not None
    ):
        errors.append("Choose one captain and a different vice-captain, both in the starting XI.")
    try:
        _tenths(state["bank"], "Bank")
        _ft(state["initial_free_transfers"])
        for p in picks:
            _tenths(p["purchase_price"], "Purchase price")
            sale = _tenths(p["selling_price"], "Selling price")
            if sale <= 0 or sale > _tenths(catalog[p["player_id"]]["now_cost"], "Market price"):
                raise ValueError(
                    "Saved selling prices exceed current market prices. "
                    "Restore and reconfirm finances or reimport."
                )
    except ValueError as exc:
        errors.append(str(exc))
    return errors


def _require_valid(state, catalog=None, finances=False):
    if state is None:
        raise ValueError("Import a team before planning.")
    errors = _validation_errors(state, catalog)
    if errors:
        raise ValueError(" ".join(errors))
    if finances and not state["finances_confirmed"]:
        raise ValueError(
            "Confirm your current squad, exact selling prices, bank and free transfers before making transfers."
        )


def _write(conn, user_id, state):
    """Persist one complete validated state, preserving each squad slot's row ID."""
    existing = {r["id"] for r in conn.execute("SELECT id FROM teams WHERE user_id=?", (user_id,))}
    desired = {p.get("id") for p in state["players"]}
    if existing and existing == desired:
        # Vacate identities first so full snapshot restore cannot conflict with
        # unique(user_id,player_id) during e.g. replacing multiple swapped slots.
        conn.execute("UPDATE teams SET player_id=-id WHERE user_id=?", (user_id,))
        for p in state["players"]:
            conn.execute(
                "UPDATE teams SET player_id=?, purchase_price=?, selling_price=?, is_captain=?, "
                "is_vice_captain=?, bench_order=?, updated_at=CURRENT_TIMESTAMP WHERE id=? AND user_id=?",
                (*[p.get(k) for k in _PLAYER_FIELDS], p["id"], user_id),
            )
    else:
        conn.execute("DELETE FROM teams WHERE user_id=?", (user_id,))
        for p in state["players"]:
            cursor = conn.execute(
                "INSERT INTO teams(user_id,player_id,purchase_price,selling_price,"
                "is_captain,is_vice_captain,bench_order) VALUES(?,?,?,?,?,?,?)",
                (user_id, *[p.get(k) for k in _PLAYER_FIELDS]),
            )
            p["id"] = cursor.lastrowid
    conn.execute("INSERT OR IGNORE INTO team_meta(user_id) VALUES(?)", (user_id,))
    values = {k: state.get(k) for k in _META_FIELDS}
    values.update(
        bank_balance=float(state["bank"]),
        free_transfers=int(state["free_transfers"]),
        history_json=json.dumps(state.get("history", [])),
        baseline_json=json.dumps(state.get("baseline")),
        revision=int(state["revision"]),
    )
    baseline = state.get("baseline")
    if baseline:
        slots = {p["player_id"]: p["id"] for p in state["players"]}
        for pick in baseline["players"]:
            if "id" not in pick and pick["player_id"] in slots:
                pick["id"] = slots[pick["player_id"]]
        values["baseline_json"] = json.dumps(baseline)
        values.update(
            original_squad_json=json.dumps(baseline["players"]),
            original_bank=float(baseline["bank"]),
            original_ft=int(baseline["free_transfers"]),
        )
    conn.execute(
        "UPDATE team_meta SET "
        + ",".join(f"{k}=?" for k in values)
        + ",updated_at=CURRENT_TIMESTAMP WHERE user_id=?",
        (*values.values(), user_id),
    )


def _public(state):
    if state is None:
        return None
    _account(state)
    state["has_original"] = bool(state.get("baseline"))
    state["history_count"] = len(state["history"])
    state["price_source"] = "manager_confirmed" if state["finances_confirmed"] else "unconfirmed_market_estimate"
    state["validation_errors"] = _validation_errors(state)
    try:
        _, pred_gw = _planning_context()
    except ValueError:
        pred_gw = 0
    state["prediction_gw"] = pred_gw
    state["predictions_stale"] = bool(
        pred_gw and state.get("plan_gw") and int(state["plan_gw"]) > pred_gw
    )
    predictions = _prediction_map()

    def score(picks):
        return sum(
            predictions.get(p["player_id"], 0) * (1 + bool(p.get("is_captain")))
            for p in picks
            if p.get("bench_order") is None
        )

    state["gross_expected_pts"] = float(score(state["players"]))
    state["expected_pts"] = float(state["gross_expected_pts"] - state["hit_points"])
    baseline = state.get("baseline")
    state["baseline_expected_pts"] = float(score(baseline["players"])) if baseline else state["gross_expected_pts"]
    state["impact"] = float(state["expected_pts"] - state["baseline_expected_pts"])
    return state


def load_team(user_id: int | None = None) -> dict | None:
    with get_conn() as conn:
        state = _read(conn, _uid(user_id))
    return _public(state)


def save_team(
    picks,
    bank,
    free_transfers,
    fpl_team_id=None,
    user_id=None,
    is_original=False,
    *,
    season=None,
    imported_gw=None,
    plan_gw=None,
    imported_at=None,
    plan_deadline=None,
    active_chip=None,
    finances_confirmed=False,
    wildcard=False,
):
    """Save a legal squad. Imports must supply its season and historical GW.

    This low-level helper deliberately does not bless unknown legacy identity or
    infer exact selling prices. Tests use complete legal squads and metadata.
    """
    catalog = _canonical_players()
    normalized_picks = [
        {
            **p,
            "purchase_price": float(_tenths(p.get("purchase_price", 0.0), "Purchase price") / 10.0),
            "selling_price": float(_tenths(p.get("selling_price", 0.0), "Selling price") / 10.0),
            "is_captain": int(p.get("is_captain", 0)),
            "is_vice_captain": int(p.get("is_vice_captain", 0)),
            "bench_order": p.get("bench_order"),
        }
        for p in picks
    ]
    state = {
        "players": normalized_picks,
        "bank": float(_tenths(bank, "Bank") / 10.0),
        "free_transfers": _ft(free_transfers),
        "initial_free_transfers": _ft(free_transfers),
        "transfers_made": 0,
        "fpl_team_id": fpl_team_id,
        "season": season,
        "imported_gw": imported_gw,
        "plan_gw": plan_gw,
        "imported_at": imported_at or datetime.now(timezone.utc).isoformat(),
        "plan_deadline": plan_deadline,
        "active_chip": active_chip,
        "wildcard": bool(wildcard),
        "finances_confirmed": bool(finances_confirmed),
        "history": [],
        "baseline": None,
        "revision": 0,
    }
    _require_valid(state, catalog)
    _account(state)
    if is_original:
        state["baseline"] = _snapshot(state)
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        previous = _read(conn, _uid(user_id))
        state["revision"] = (previous["revision"] + 1) if previous else 1
        _write(conn, _uid(user_id), state)
    return load_team(user_id)


def fetch_squad_from_fpl(team_id: int, gw: int) -> dict:
    url = _FPL_PICKS_URL.format(team_id=team_id, gw=gw)
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "fpl-intelligence/1.0"})
    except requests.Timeout:
        raise ValueError("FPL API request timed out. Try again in a moment.") from None
    except requests.ConnectionError:
        raise ValueError("Could not reach the FPL API. Check your connection and try again.") from None
    except requests.RequestException:
        raise ValueError("Could not load squad from the FPL API. Try again later.") from None

    if resp.status_code == 503:
        raise RuntimeError("FPL servers are currently being updated. Try again in a few minutes.")
    if resp.status_code == 404:
        raise RuntimeError(f"Team ID {team_id} not found. Check your team ID and try again.")
    try:
        resp.raise_for_status()
    except requests.HTTPError:
        raise ValueError(
            f"FPL API returned HTTP {resp.status_code} while loading team {team_id}. Try again later."
        ) from None
    except requests.RequestException:
        raise ValueError("Could not load squad from the FPL API. Try again later.") from None

    try:
        data = resp.json()
    except ValueError:
        raise RuntimeError("FPL API returned an unexpected response. Try again later.") from None

    if isinstance(data, str):
        raise RuntimeError(f"FPL API: {data}")
    if not isinstance(data, dict) or "picks" not in data or "entry_history" not in data:
        detail = data.get("detail", "Unexpected API response") if isinstance(data, dict) else "Unexpected API response"
        raise RuntimeError(f"FPL API: {detail}")
    entry_history = data.get("entry_history")
    if not isinstance(entry_history, dict):
        raise ValueError("FPL API returned an invalid entry history payload.")
    raw_bank = entry_history.get("bank")
    try:
        bank = float(raw_bank or 0) / 10.0
    except (TypeError, ValueError):
        raise ValueError("FPL API returned an invalid bank balance.") from None
    return {
        "picks": data["picks"],
        "bank": bank,
        "active_chip": data.get("active_chip"),
    }


def _live_event_context():
    """Check official deadlines at import; subsequent mutations enforce saved deadline."""
    try:
        response = requests.get(
            _FPL_BOOTSTRAP_URL,
            timeout=10,
            headers={"User-Agent": "fpl-intelligence/1.0"},
        )
        if response.status_code == 503:
            raise ValueError("FPL servers are currently being updated. Try again in a few minutes.")
        response.raise_for_status()
    except requests.Timeout:
        raise ValueError("FPL API timed out while checking the current gameweek. Try again in a moment.") from None
    except requests.ConnectionError:
        raise ValueError("Could not reach the FPL API. Check your connection and try again.") from None
    except requests.HTTPError:
        raise ValueError("FPL API returned an error while checking the current gameweek. Try again later.") from None
    except requests.RequestException:
        raise ValueError("Could not verify the current FPL season and deadline. Try importing again later.") from None

    try:
        payload = response.json()
        events = payload["events"]
        now = datetime.now(timezone.utc)
        first = next(e for e in events if e.get("id") == 1 and e.get("deadline_time"))
        year = datetime.fromisoformat(first["deadline_time"].replace("Z", "+00:00")).year
        future = sorted(
            (
                e
                for e in events
                if e.get("deadline_time")
                and datetime.fromisoformat(e["deadline_time"].replace("Z", "+00:00")) > now
            ),
            key=lambda e: e["id"],
        )
    except (KeyError, TypeError, ValueError, StopIteration):
        raise ValueError("Could not verify the current FPL season and deadline. Try importing again later.") from None

    if not future:
        raise ValueError("The FPL season has ended; no upcoming gameweek is available.")
    event = future[0]
    return f"{year}-{str(year + 1)[-2:]}", int(event["id"]), event["deadline_time"]


def import_team_from_fpl(team_id, free_transfers=1, user_id=None):
    try:
        parsed_id = int(team_id)
        if parsed_id <= 0 or parsed_id != float(team_id):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Enter a positive integer FPL team ID.") from None
    _ft(free_transfers)
    season, gw = _planning_context()
    live_season, live_gw, deadline = _live_event_context()
    if live_season != season:
        raise ValueError(
            "Local predictions are for a different season than live FPL. "
            "Refresh the data pipeline before importing."
        )
    if live_gw < gw:
        raise ValueError(
            "Local predictions are ahead of live FPL. "
            "Refresh the data pipeline before importing."
        )
    if live_gw <= 1:
        raise ValueError("Public picks are unavailable before your first gameweek deadline.")
    imported_gw = live_gw - 1
    data = fetch_squad_from_fpl(parsed_id, imported_gw)
    if data.get("active_chip") == "freehit":
        raise ValueError(
            "The latest public squad used Free Hit and is temporary. "
            "Its permanent squad and current bank cannot be verified by this import; "
            "import after the next normal deadline."
        )
    catalog = _canonical_players()
    picks = []
    for pick in data["picks"]:
        pid = int(pick["element"])
        if pid not in catalog:
            raise ValueError("An imported player is missing from current metadata. Refresh data before importing.")
        price = float(_tenths(catalog[pid]["now_cost"], "Market price") / 10.0)
        # Zero marks unknown acquisition price. Selling price remains a visible
        # market estimate until explicit manager confirmation.
        picks.append({
            "player_id": pid,
            "purchase_price": 0.0,
            "selling_price": price,
            "is_captain": int(bool(pick.get("is_captain"))),
            "is_vice_captain": int(bool(pick.get("is_vice_captain"))),
            "bench_order": int(pick["position"]) - 11 if int(pick["position"]) > 11 else None,
        })
    return save_team(
        picks,
        data["bank"],
        free_transfers,
        parsed_id,
        user_id,
        True,
        season=live_season,
        imported_gw=imported_gw,
        plan_gw=live_gw,
        plan_deadline=deadline,
        active_chip=data.get("active_chip"),
        finances_confirmed=False,
    )


def _check_revision(state, expected_revision):
    if expected_revision is not None and (state is None or state["revision"] != expected_revision):
        raise ValueError("Your plan changed in another tab. Refresh the page and try again.")


def _mutate(change, user_id=None, *, finances=False, action="change", expected_revision=None):
    catalog = _canonical_players()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        state = _read(conn, _uid(user_id))
        _check_revision(state, expected_revision)
        _require_valid(state, catalog, finances)
        before = _snapshot(state)
        change(state, catalog)
        _account(state)
        _require_valid(state, catalog)
        if _snapshot(state) != before:
            state["history"].append({"action": action, "before": before})
            state["revision"] += 1
            _write(conn, _uid(user_id), state)
    return _public(state)


def configure_plan(
    bank,
    free_transfers,
    selling_prices: dict[int, float],
    wildcard: bool | None = None,
    user_id=None,
    *,
    expected_revision=None,
):
    """Confirm real ownership/finances before transfers; retain the import lineup baseline."""
    def change(state, catalog):
        if state["transfers_made"]:
            raise ValueError("Restore your original squad before changing confirmed finances.")
        prices = {int(pid): price for pid, price in selling_prices.items()}
        if set(prices) != {p["player_id"] for p in state["players"]}:
            raise ValueError("Confirm an exact selling price for all 15 owned players.")
        state["bank"] = float(_tenths(bank, "Bank") / 10.0)
        state["initial_free_transfers"] = _ft(free_transfers)
        if wildcard is not None:
            state["wildcard"] = bool(wildcard)
        state["finances_confirmed"] = True
        normalized_prices: dict[int, float] = {}
        for p in state["players"]:
            sale = _tenths(prices[p["player_id"]], "Selling price")
            if not 0 < sale <= _tenths(catalog[p["player_id"]]["now_cost"], "Market price"):
                raise ValueError("Selling price must be positive and cannot exceed the current market price.")
            sale_float = float(sale / 10.0)
            p["selling_price"] = sale_float
            normalized_prices[p["player_id"]] = sale_float
        _account(state)
        baseline = deepcopy(state.get("baseline") or _snapshot(state))
        baseline["bank"] = float(state["bank"])
        baseline["initial_free_transfers"] = int(state["initial_free_transfers"])
        baseline["free_transfers"] = int(state["initial_free_transfers"])
        baseline["finances_confirmed"] = True
        # Preserve baseline["wildcard"] unless wildcard was explicitly passed,
        # so transient wildcard exploration never leaks into the baseline.
        if wildcard is not None:
            baseline["wildcard"] = bool(wildcard)
        else:
            baseline["wildcard"] = bool(baseline.get("wildcard", False))
        for p in baseline["players"]:
            p["selling_price"] = normalized_prices[p["player_id"]]
        state["baseline"] = baseline

    # Confirmation establishes finances, not an undoable squad action: old
    # unconfirmed estimates must never replace authoritative manager values.
    catalog = _canonical_players()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        state = _read(conn, _uid(user_id))
        _check_revision(state, expected_revision)
        # Allow reconciling sale values after a current-market price fall.
        if state is None:
            raise ValueError("Import a team before planning.")
        errors = [e for e in _validation_errors(state, catalog) if not e.startswith("Saved selling prices exceed")]
        if errors:
            raise ValueError(" ".join(errors))
        change(state, catalog)
        _require_valid(state, catalog)
        # If history contains any intermediate transfer snapshots (e.g. an A->B->A
        # round-trip back to 0 net transfers), drop stale transfer history cleanly
        # instead of crashing or corrupting intermediate bank balances.
        current_ids = {p["player_id"] for p in state["players"]}
        has_transfer_history = any(
            entry.get("action") == "transfer"
            or {p["player_id"] for p in entry.get("before", {}).get("players", [])} != current_ids
            for entry in state["history"]
        )
        if has_transfer_history:
            state["history"] = []
        else:
            price_by_pid = {p["player_id"]: p["selling_price"] for p in state["players"]}
            for entry in state["history"]:
                snapshot = entry["before"]
                snapshot.update({
                    "bank": state["bank"],
                    "free_transfers": state["free_transfers"],
                    "initial_free_transfers": state["initial_free_transfers"],
                    "finances_confirmed": state["finances_confirmed"],
                })
                if wildcard is not None:
                    snapshot["wildcard"] = state["wildcard"]
                for p in snapshot["players"]:
                    p["selling_price"] = price_by_pid[p["player_id"]]
        state["revision"] += 1
        _write(conn, _uid(user_id), state)
    return _public(state)


def apply_transfer(out_player_id, in_player_id, in_player_cost, user_id=None, *, expected_revision=None):
    def change(state, catalog):
        if in_player_id not in catalog:
            raise ValueError("Incoming player is missing from current FPL metadata.")
        outgoing = next((p for p in state["players"] if p["player_id"] == out_player_id), None)
        if outgoing is None:
            raise ValueError("Outgoing player is no longer in your squad. Refresh your plan.")
        if any(p["player_id"] == in_player_id for p in state["players"]):
            raise ValueError("Incoming player is already in your squad.")
        canonical_cost = _tenths(catalog[in_player_id]["now_cost"], "Market price")
        if _tenths(in_player_cost, "Incoming price") != canonical_cost:
            raise ValueError("Incoming price has changed. Refresh the suggestions before confirming.")
        if catalog[in_player_id]["position"] != catalog[out_player_id]["position"]:
            raise ValueError("A transfer must replace a player in the same position.")
        outgoing.update(
            player_id=int(in_player_id),
            purchase_price=float(canonical_cost / 10.0),
            selling_price=float(canonical_cost / 10.0),
        )
        baseline = state.get("baseline")
        if baseline:
            originals = {p["player_id"]: p for p in baseline["players"]}
            current_ids = {p["player_id"] for p in state["players"]}
            for p in state["players"]:
                if p["player_id"] in originals:
                    original = originals[p["player_id"]]
                    p.update(
                        purchase_price=float(original["purchase_price"]),
                        selling_price=float(original["selling_price"]),
                    )
            new_bank = (
                _tenths(baseline["bank"], "Bank")
                + sum(_tenths(p["selling_price"]) for pid, p in originals.items() if pid not in current_ids)
                - sum(_tenths(p["purchase_price"]) for p in state["players"] if p["player_id"] not in originals)
            )
        else:
            raise ValueError("Reimport your team to establish the starting squad before transferring.")
        if new_bank < 0:
            raise ValueError("Insufficient bank balance for this transfer.")
        state["bank"] = float(new_bank / 10.0)

    result = _mutate(change, user_id, finances=True, action="transfer", expected_revision=expected_revision)
    result["undo"] = {"revision": result["revision"]}
    return result


def set_wildcard(enabled, user_id=None, *, expected_revision=None):
    return _mutate(
        lambda state, _: state.update(wildcard=bool(enabled)),
        user_id,
        action="wildcard",
        expected_revision=expected_revision,
    )


def _repair_captaincy(state, predictions):
    starters = [p for p in state["players"] if p["bench_order"] is None]
    starters.sort(key=lambda p: (-predictions.get(p["player_id"], 0), p["player_id"]))
    captain = next((p for p in starters if p["is_captain"]), None)
    vice = next((p for p in starters if p["is_vice_captain"]), None)
    if captain is None:
        captain = next(p for p in starters if p is not vice)
    if vice is None or vice is captain:
        vice = next(p for p in starters if p is not captain)
    for p in state["players"]:
        p["is_captain"] = int(p is captain)
        p["is_vice_captain"] = int(p is vice)


def swap_positions(bench_pid, xi_pid, user_id=None, *, expected_revision=None):
    predictions = _prediction_map()

    def change(state, _):
        bench = next((p for p in state["players"] if p["player_id"] == bench_pid), None)
        xi = next((p for p in state["players"] if p["player_id"] == xi_pid), None)
        if bench is None or bench["bench_order"] is None or xi is None or xi["bench_order"] is not None:
            raise ValueError("Select a current bench player and a current starting player.")
        bench["bench_order"], xi["bench_order"] = None, bench["bench_order"]
        _repair_captaincy(state, predictions)

    return _mutate(change, user_id, action="lineup swap", expected_revision=expected_revision)


def reassign_captaincy(user_id=None):
    """Compatibility: swaps now repair captaincy within their own transaction."""
    state = load_team(user_id)
    _require_valid(state)
    return state


def set_captaincy(captain_pid, vice_pid, user_id=None, *, expected_revision=None):
    def change(state, _):
        starters = {p["player_id"] for p in state["players"] if p["bench_order"] is None}
        if captain_pid == vice_pid or captain_pid not in starters or vice_pid not in starters:
            raise ValueError("Captain and vice-captain must be different starting players.")
        for p in state["players"]:
            p["is_captain"] = int(p["player_id"] == captain_pid)
            p["is_vice_captain"] = int(p["player_id"] == vice_pid)

    return _mutate(change, user_id, action="captaincy", expected_revision=expected_revision)


def set_bench_order(outfield_pids: list[int], user_id=None, *, expected_revision=None):
    def change(state, catalog):
        bench = [
            p
            for p in state["players"]
            if p["bench_order"] is not None and catalog[p["player_id"]]["position"] != "GKP"
        ]
        if len(outfield_pids) != 3 or set(outfield_pids) != {p["player_id"] for p in bench}:
            raise ValueError("Order all three outfield substitutes exactly once.")
        for p in bench:
            p["bench_order"] = outfield_pids.index(p["player_id"]) + 2

    return _mutate(change, user_id, action="bench order", expected_revision=expected_revision)


def undo_last_action(user_id=None, *, expected_revision=None):
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        state = _read(conn, _uid(user_id))
        _check_revision(state, expected_revision)
        _require_valid(state)
        if not state["history"]:
            raise ValueError("There are no planned actions to undo.")
        entry = state["history"].pop()
        state.update(entry["before"])
        _account(state)
        _require_valid(state)
        state["revision"] += 1
        _write(conn, _uid(user_id), state)
    return _public(state)


def undo_transfer(undo_info=None, user_id=None):
    """Compatibility wrapper: never trust client snapshots or skip later actions."""
    return undo_last_action(user_id)


def restore_original_squad(user_id=None, *, expected_revision=None):
    catalog = _canonical_players()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        state = _read(conn, _uid(user_id))
        _check_revision(state, expected_revision)
        if state is None or not state.get("baseline"):
            raise ValueError("No current-season original squad snapshot found. Reimport your team.")
        restored_baseline = deepcopy(state["baseline"])
        clamped = False
        for p in restored_baseline["players"]:
            meta = catalog.get(p["player_id"])
            if meta is not None:
                market_tenths = _tenths(meta["now_cost"], "Market price")
                sale_tenths = _tenths(p["selling_price"], "Selling price")
                if sale_tenths > market_tenths:
                    p["selling_price"] = float(market_tenths / 10.0)
                    clamped = True
        if clamped:
            restored_baseline["finances_confirmed"] = False
            state["baseline"] = deepcopy(restored_baseline)
        state.update(restored_baseline)
        state["history"] = []
        state["transfers_made"] = 0
        _account(state)
        _require_valid(state, catalog)
        state["revision"] += 1
        _write(conn, _uid(user_id), state)
    return _public(state)


def delete_team(user_id=None):
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM teams WHERE user_id=?", (_uid(user_id),))
        conn.execute("DELETE FROM team_meta WHERE user_id=?", (_uid(user_id),))
