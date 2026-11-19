# Prediction Data Integrity

This document defines how FPL Intelligence prevents leaking future or partial gameweek data into feature engineering, model training, and historical evaluation.

## Problem Summary

- Predictions for GW `N+1` are generated from feature rows at GW `N`.
- If training also uses GW `N` rows, their target (`pts_next_gw`) comes from GW `N+1` actual points.
- When GW `N+1` is still partial (or has not yet been played), those targets are missing/noisy and must never enter training.
- Similarly, rolling statistics and opponent strength must reflect everything completed **up through GW `N`** without either leaking GW `N+1` outcomes or lagging a week behind.

## Integrity Rules

1. **Completion gate**  
   A GW is considered complete only if its feature row count is at least
   `max(0.85 * median(round counts seen so far), 100)` — see
   `src/utils.completeness_threshold()`. This scales with the season's
   actual player pool instead of a constant tuned to one season's size
   (which silently breaks when the pool grows or shrinks).

2. **Prediction GW selection**  
   `latest_complete_gw = max(round with count >= threshold)`  
   `predict_gw = latest_complete_gw + 1`  
   If no round meets the threshold yet (season just started), `get_latest_gw()`
   returns `0` and the app shows a "season warming up" state instead of
   predicting — see `app/data_loader.predictions_available()`.

3. **Hard train/inference split (leakage guard)**  
   - Train only on `round < latest_complete_gw` (where `pts_next_gw` is a completed GW)
   - Predict only from rows where `round == latest_complete_gw`
   - Never train on the same round used for current inference

4. **Feature alignment (completed GW `N` -> target GW `N+1`, zero future leakage)**  
   - Every feature row at `(player_id, round = N)` represents the information state available **immediately after GW `N` finishes** and **before GW `N+1` kicks off**.
   - Rolling player features (`rolling_pts_*`, `rolling_minutes_*`, `rolling_xg_*`, `rolling_xa_*`, `rolling_bps_*`, `rolling_saves_*`, `rolling_starts_*`, `rolling_defcon_*`, `form_streak`, `minutes_consistency`, `xg_overperformance`, etc.) aggregate completed performance **up through and including GW `N`**.
   - They never access GW `N+1` or later, and unlike a double-shifted window they do not drop GW `N`'s just-completed performance from GW `N+1` predictions.
   - The target `pts_next_gw` is strictly the player's total points in **GW `N+1`**.

5. **Canonical `(player_id, round)` grid for Blank & Double GWs + `n_fixtures_next`**  
   - Before rolling features or targets are computed, merged rows are collapsed to exactly one row per `(player_id, round)` (summing match totals across both fixtures in a Double GW so fixture joins never inflate row weights).
   - Player histories are then **reindexed onto a contiguous `(player_id, round)` grid** spanning the player's active rounds through the latest completed GW. Blank Gameweeks appear explicitly as `0`-minute / `0`-point rows rather than silently skipping a GW (which would corrupt `shift(-1)` target alignment onto GW `N+2` and distort rolling averages).
   - Upcoming fixture context computes `n_fixtures_next` (number of fixtures the player's club plays in GW `N+1`: `0` = Blank GW, `1` = Single GW, `2+` = Double GW) alongside `has_fixture = int(n_fixtures_next > 0)` and mean `fdr_next` / `is_home_next` across GW `N+1` matches.

6. **Leak-free opponent defensive strength (`opp_goals_conceded_avg` as of `round`)**  
   - Each club's rolling goals conceded average is computed from finished fixtures **strictly up through `round = N`** (never incorporating goals conceded in GW `N+1` or later).
   - That as-of-`round` defensive form is then joined onto the player's GW `N+1` opponent(s) and averaged when a club faces two opponents in a Double GW.

7. **One player = one row in app/optimizer pools**  
   Duplicate rows for the same `player_id` are collapsed to one latest-state row before squad optimization or page rendering.

8. **Out-of-sample frozen snapshot evaluation on `/results`**  
   - Each pipeline run freezes pre-deadline forecasts for `predict_gw = latest_complete_gw + 1` into `data/predictions/gw{predict_gw}.parquet`.
   - `/results` (and `app/data_loader.get_season_calibration()`) evaluates historical MAE, within-2-pts accuracy, bias, and player-by-player diffs strictly against these **frozen out-of-sample snapshots** joined to realized `fpl_gameweeks.parquet` actuals, rather than retroactively re-predicting old rounds with a newer model trained on later gameweeks.

## Where This Is Enforced

- Leakage-safe training split & frozen snapshot generation:
  - `scripts/refresh_pipeline.py`
  - `scripts/rebuild_from_local_data.py`
- Feature alignment, BGW/DGW reindexing, `n_fixtures_next`, and as-of-`round` opponent stats:
  - `src/features/engineer.py`
- Single-source feature schema & lazy inference:
  - `src/models/predict.py`
  - `models/feature_cols.json`
- Player-level dedupe & frozen-snapshot calibration:
  - `app/data_loader.py`
  - `app/pages/results.py`
  - `src/models/optimize.py`

## Operational Notes

- The pipeline is **FPL-Opta-first**: official FPL API data (including Opta xG/xA/starts/BPS/availability) drives core modeling; Understat GET endpoints serve as optional, non-blocking enrichment (`shots`, `key_passes`) so Understat outages or lag never stall predictions.
- Stage 1 fetches FPL GW data as soon as FPL marks a GW as finished.
- Stage 2 runs full enrichment, feature rebuild, retraining, and frozen snapshot writing.
- A manual full refresh can be run with `./venv/bin/python scripts/refresh_pipeline.py`.
- For code-only rebuilds without API calls, run `./venv/bin/python scripts/rebuild_from_local_data.py`.
- After new artifacts are written, restart/redeploy Dash so cached loaders pick up updated files.

## Season Rollover

- Training is **current-season-only, by design** — no cross-season training
  rows are ever mixed in, since player performance can shift significantly
  season to season (form, club changes, role changes). This means the model
  is intentionally unavailable (not degraded, not backfilled from last
  season) until enough current-season gameweeks have accrued to train on.
- On each Stage 1 run, `src/utils.current_season_start_year()` derives the
  season from the FPL API. If it differs from `pipeline_state.json`'s
  `season` field, `src/utils.archive_season()` moves the previous season's
  raw data, processed features, predictions, and model artefacts into
  `data/archive/{season}/`, then resets the fetch counters to 0. This is
  idempotent and safe to run unconditionally every day.
- `player_id_map.parquet` is season-scoped too (FPL player IDs are not
  stable across seasons) and gets archived along with everything else.
  Rebuild it for the new season with `./venv/bin/python scripts/build_id_map.py`.
