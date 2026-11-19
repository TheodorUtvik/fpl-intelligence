# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Run the app (dev)
./venv/bin/python -m app.app              # http://127.0.0.1:8050

# Run tests and linter
./venv/bin/pytest
./venv/bin/ruff check .

# Run the full data + ML pipeline manually
./venv/bin/python scripts/refresh_pipeline.py

# Rebuild features/model from local raw data (no API calls)
./venv/bin/python scripts/rebuild_from_local_data.py

# Production server
gunicorn app.app:server
```

`pyproject.toml` configures `pytest` (`testpaths = ["tests"]`) and `ruff` (`target-version = "py312"`, `line-length = 110`).

## Architecture Overview

This is a Fantasy Premier League analytics dashboard. There are two independent layers: a **data/ML pipeline** (run via scripts/CI) and a **Dash web app** (served at runtime).

### Data & ML Pipeline

The pipeline is **FPL-Opta-first** with **Understat GET endpoints as optional, non-blocking enrichment**. Official FPL gameweek/bootstrap data provides primary Opta underlying metrics (`expected_goals`, `expected_assists`, `starts`, `bps`, `saves`, defensive contributions, `chance_of_playing_next_round`), while Understat supplements `shots` and `key_passes` whenever available without ever blocking a refresh.

```
FPL API (primary Opta stats) + optional Understat GET enrichment
  -> data/raw/fpl_*.parquet (+ optional understat_*.parquet)   (scripts/check_and_fetch_fpl.py)
  -> data/processed/merged_players.parquet                    (FPL-first + rapidfuzz Understat merge)
  -> data/processed/features.parquet                          (src/features/engineer.py)
  -> models/xgboost_model.json + models/feature_cols.json     (src/models/predict.py)
  -> data/predictions/gw{N}.parquet                           (frozen prediction snapshot per GW)
```

Key engineering rules in `src/features/engineer.py`:
- **Single-source `feature_cols`:** Model feature columns are defined once and persisted to `models/feature_cols.json` so engineering, training, and inference stay aligned.
- **Canonical `(player_id, round)` grid & alignment:** Merged rows are collapsed per `(player_id, round)` and reindexed across Blank/Double GWs so Blank GWs are explicit zero-minute rows and `n_fixtures_next` distinguishes BGW (`0`), SGW (`1`), and DGW (`2+`). Rolling features at `round = N` aggregate completed history up through GW `N` (inclusive, zero leakage from GW `N+1`) to predict `pts_next_gw` (GW `N+1`). `opp_goals_conceded_avg` is computed strictly as of `round = N`.
- **Lazy model & SHAP initialization:** XGBoost and `shap.TreeExplainer` are lazy-imported in `src/models/predict.py`, and the TreeExplainer is built lazily in memory from `xgboost_model.json` on demand (no `shap_explainer.pkl` is committed to git).

CI runs daily via `.github/workflows/refresh_fpl.yml` and `.github/workflows/refresh_full.yml`, auto-committing artifacts when data or model outputs change.

### Dash App

**Entry point:** `app/app.py` registers all pages (`use_pages=True`), builds the sidebar/topbar shell with zero-FOUC theme bootstrap, and exposes `server` for Gunicorn.

**Cached data access:** `app/data_loader.py` is the single source of truth for all pages. Heavy functions (`load_features`, `get_predictor`, `get_players_with_predictions`, `get_season_calibration`, etc.) are wrapped in `@lru_cache`. Pages import from here, never from `src/` directly.

**Pages (`app/pages/`):** `home`, `top50`, `player`, `optimizer`, `my_team`, `results`. Each calls `dash.register_page(__name__, path=...)`.

**Shared components (`app/components/`):** `pitch.py` (shared HTML/CSS pitch and bench renderer), `club_badge.py`, `shap_summary.py` (plain-English SHAP bucket summary and confidence badges), `fixture_horizon.py` (multi-GW SGW/BGW/DGW FDR pills), `sidebar.py`, `warming_up.py`.

**SQLite persistence (`app/db.py`, `app/team_manager.py`):** Team state is stored in `data/fpl.db` using **WAL journal mode** (`PRAGMA journal_mode = WAL`) for safe concurrent Gunicorn worker reads/writes, with three tables: `users`, `teams` (15 rows per user, `bench_order=NULL` means starter), and `team_meta`. `DEFAULT_USER_ID = 123` (single-user mode, multi-user ready). Business logic lives in `team_manager.py`; `db.py` handles schema init/migrations and the `get_conn()` context manager.

## My Team Page: Callback Architecture

`app/pages/my_team.py` has the most complex callback wiring. Key rules:

**Single writer per store.** `mt-selected` has exactly one server-side writer (`update_selected`). This avoids the Dash 4 bug where `allow_duplicate=True` callbacks writing `no_update` produce `dc[namespace][function_name] is not a function` errors in the browser.

**0ms clientside click relay (no polling).** Clicking a player token triggers an idempotently guarded JS delegated event listener (`window._mtDelegatedBound`) that writes directly via `window.dash_clientside.set_props('mt-click-relay', { data: { pid, ts: Date.now() } })` with zero polling delay (no `dcc.Interval`). Closing the panel writes to `mt-close-relay`. The single `update_selected` server callback reads both relays and writes `mt-selected`.

**Inline confirmation bar.** Transfer commits and destructive plan actions use an inline confirmation bar rather than blocking browser alerts or accidental single-click writes.

**Shared pitch renderer.** The pitch and bench views are rendered via `app/components/pitch.py` (shared with the Optimizer page).

**Dynamically rendered components fire callbacks on appearance.** When dynamic callbacks add buttons like `mt-reimport-btn` or `mt-undo-btn` to the DOM, Dash 4 fires their callbacks with `n_clicks=0` even with `prevent_initial_call=True`. Every callback whose Input component is dynamically rendered must guard with `if not n_clicks: return dash.no_update`.

**Stable pitch layout.** Starters are sorted by `(position_order, row_id)` where `row_id` is the DB `teams.id` column. This stays stable across transfers because `apply_transfer` performs an `UPDATE` (not DELETE+INSERT), preserving `teams.id`. Never sort starters by `predicted_pts`.

**Undo stack.** `mt-undo-stack` is a list (most recent last). Confirming a transfer pushes a pre-transfer snapshot; undoing pops and restores player IDs, prices, FT count, bank balance, and points delta.

## Squad Optimizer

`src/models/optimize.py` uses PuLP + CBC to solve a binary ILP: maximise predicted points subject to configurable budget (slider up to £100m+), squad size (15), positional quotas (2 GKP / 5 DEF / 5 MID / 3 FWD), max 3 per club, captain selection (2×), and chip modes (standard XI + captain, Bench Boost scoring all 15 players, Free Hit single-GW focus). Solves in under 1 second for ~400+ players.

## Design System & Motion UX

All styling lives in `app/assets/custom.css` using CSS custom properties (`--ink`, `--accent`, `--bg-elev`, etc.) with `[data-theme='dark']` overrides and `oklch()` semantic accents. Font stack: Inter (body), JetBrains Mono (`mono`), Instrument Serif (`serif`). Do not add inline styles for colours or typography, never use em-dashes (`—`) in visible UI copy, never add pulsing status dots, and never use thick colored left tick bars on alerts or banners (keep uniform `1px` borders; distinguish fault/error messages via `color="danger"` + `.alert-fault-tag` from advisory warnings).

For **all** UI, CSS, clientside JS, motion, and accessibility work, read and follow `.agents/skills/editorial-dash-motion-ux/SKILL.md`.

## Owner / Local Testing Config

- **Owner's FPL Team ID:** `888630` (keep out of hardcoded public UI input defaults, use for local testing/imports).
- **FPL Public API Caveat:** `/api/entry/{team_id}/event/{gw}/picks/` only returns the last **locked deadline** squad. Pre-deadline transfers or lineup tweaks made in the official FPL app stay private behind FPL login until the upcoming gameweek deadline locks.
