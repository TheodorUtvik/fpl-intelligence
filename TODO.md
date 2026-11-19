# FPL Intelligence — TODO

Items deferred from active development, plus recently completed milestones kept here for traceability.

---

## Completed

### ✅ Understat resilience & FPL-Opta-first pipeline
- Official FPL API Opta metrics (`expected_goals`, `expected_assists`, `starts`, `bps`, `saves`, defensive contributions) are now the primary underlying stats source.
- Understat GET API endpoints (`getLeagueData` / `getPlayerData`) run as optional, non-blocking enrichment (`shots`, `key_passes`), paired with `src/utils.understat_ready_for_gw()` and a hard deadline fallback so Understat outages or delays never stall a gameweek refresh.

### ✅ Player availability feature (`chance_of_playing_next_round`)
- `chance_of_playing_next_round` from FPL bootstrap is integrated as a model feature alongside status flags and surfaced in SHAP confidence badges on player profile pages (`app/components/shap_summary.py`).

### ✅ Budget slider on Optimizer page
- `/optimizer` exposes a configurable budget control wired directly into `FPLOptimizer` ILP constraints rather than hardcoding £100m.

### ✅ Bench Boost & Free Hit chip support on Optimizer page
- `/optimizer` includes chip selection adjusting the ILP objective and constraints (Bench Boost scores all 15 squad members; Free Hit optimises a single-GW squad).

### ✅ Deployment & cold-start readiness (Render)
- Configured `render.yaml`, `Procfile`, Gunicorn entry (`app.app:server`), SQLite WAL mode for multi-worker safety, lazy XGBoost + in-memory `shap.TreeExplainer` loading (no committed `shap_explainer.pkl`), and graceful warming-up states when predictions are not yet available after a season rollover.

---

## Creative automations (not yet implemented)

### 1. Pre-deadline captain/transfer digest email

Fire **Friday ~18:00 UTC** (before Saturday deadlines) via GitHub Actions.

Script would:
- Pull top 5 captain picks with predicted pts from the current prediction snapshot
- Pull top 3 single-transfer recommendations for a configurable squad
- Format into a plain-text or HTML email
- Send via a free transactional email service (Resend, Mailgun, SendGrid free tier)

Config needed: recipient email address stored as a GitHub secret.

Stretch: make it configurable per team — pass your squad IDs in a config file and get
personalised transfer suggestions.

### 2. Automatic GW review report committed to repo

Fire Monday morning after Stage 1 FPL fetch (actual GW points now available).

Script would replicate the logic in `notebooks/07_gw_review.ipynb` as a standalone
Python script:
- Load GW N predictions (from `data/predictions/gwN.parquet`)
- Load actual GW N points (from fresh `fpl_gameweeks.parquet`)
- Compute MAE, within-2pts %, Pearson r
- Write `reports/gw{N}_review.json` with summary stats
- Optionally write a `reports/gw{N}_review.md` human-readable summary

Builds up a season-long record of model performance, browsable on GitHub.

### 3. Player status / injury alert

Fire **daily 09:00 UTC** via a lightweight GitHub Actions workflow (~2 min).

Script would:
- Fetch FPL bootstrap `elements[]` -> check `status` field (a=available, d=doubtful, i=injured)
- Compare against previous day's status (stored in `data/player_status_cache.json`)
- If any top-50 predicted player changed status -> send email alert or post GitHub issue

Most useful mid-week when injury news breaks before the transfer deadline.

### 4. Price change monitoring

FPL player prices change overnight based on ownership. Fire **daily 08:00 UTC**.

Script would:
- Fetch current `now_cost` from FPL bootstrap
- Compare against cached prices from previous day
- Alert on price rises/falls for players above a predicted_pts threshold

Useful for transfer timing — buy a player before their price rises.

---

## Feature improvements (model)

- **Opponent defensive strength (home/away split)** — `opp_goals_conceded_avg` is computed leak-free as of `round` in `FeatureEngineer._fixture_features()`, and could be further split into separate home vs. away defensive strength features.

- **Expand Understat `id_map` each season** — run `scripts/build_id_map.py` at the start of each season to pick up promoted clubs and new signings for supplementary Understat `shots` / `key_passes` coverage.
