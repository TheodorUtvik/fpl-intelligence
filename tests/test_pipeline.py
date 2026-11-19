"""
Tests for pipeline integrity:
  - 1-to-1 team-aware ID map & normalised manual overrides (scripts/build_id_map.py)
  - Blank GW training safety, GW<=38 snapshot cap, defensive ID-map dedup,
    and Understat-optional graceful fallback (scripts/refresh_pipeline.py)
  - FPLPredictor lazy SHAP (no .pkl), >=0 clipping, missing-col handling,
    schema-derived feature_cols, adaptive regularization (src/models/predict.py)
  - FPLClient hardening & UnderstatClient GET endpoints + EPL filtering
  - rebuild_from_local_data cold-start & --features-only behaviour
"""

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

from scripts import rebuild_from_local_data, refresh_pipeline
from scripts.build_id_map import build_id_map, build_or_update_id_map
from src.data.fpl_client import FPLClient
from src.data.understat_client import UnderstatClient, extract_epl_teams
from src.features.engineer import MODEL_FEATURE_COLS
from src.models.predict import FPLPredictor

# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_sample_pool(n_rounds: int = 4, final_gw: int | None = None):
    """Build a synthetic FPL dataset (players, teams, fixtures, gw_df)."""
    rounds = list(range(1, n_rounds + 1)) if final_gw is None else [final_gw - 2, final_gw - 1, final_gw]
    teams = pd.DataFrame([
        {"id": 1, "name": "Arsenal", "short_name": "ARS"},
        {"id": 2, "name": "Brentford", "short_name": "BRE"},
    ])
    players = pd.DataFrame([
        {
            "id": 10, "first_name": "Bukayo", "second_name": "Saka", "web_name": "Saka",
            "element_type": 3, "position": "MID", "team": 1, "now_cost": 10.0,
            "chance_of_playing_next_round": 100.0,
        },
        {
            "id": 20, "first_name": "Igor", "second_name": "Thiago Nascimento Rodrigues",
            "web_name": "Thiago", "element_type": 4, "position": "FWD", "team": 2, "now_cost": 6.5,
            "chance_of_playing_next_round": 75.0,
        },
    ])
    fix_rows = []
    for r in rounds + [rounds[-1] + 1]:
        if r > 38:
            continue
        fix_rows.append({
            "id": r, "event": r, "team_h": 1, "team_a": 2,
            "team_h_difficulty": 2, "team_a_difficulty": 4,
            "team_h_score": 2 if r <= rounds[-1] else None,
            "team_a_score": 1 if r <= rounds[-1] else None,
            "finished": r <= rounds[-1],
            "kickoff_time": pd.Timestamp("2026-08-15", tz="UTC") + pd.Timedelta(days=7 * (r - 1)),
        })
    fixtures = pd.DataFrame(fix_rows)

    gw_rows = []
    for r in rounds:
        ko = fixtures.loc[fixtures["event"] == r, "kickoff_time"].iloc[0]
        gw_rows.append({
            "player_id": 10, "round": r, "total_points": 8, "minutes": 90,
            "goals_scored": 1, "assists": 0, "clean_sheets": 0, "goals_conceded": 1,
            "own_goals": 0, "penalties_saved": 0, "penalties_missed": 0,
            "yellow_cards": 0, "red_cards": 0, "saves": 0, "bonus": 2, "bps": 32,
            "influence": 40.0, "creativity": 35.0, "threat": 50.0, "ict_index": 12.5,
            "expected_goals": 0.65, "expected_assists": 0.30,
            "starts": 1, "defensive_contribution": 4,
            "value": 10.0, "selected": 2_000_000, "was_home": True,
            "opponent_team": 2, "kickoff_time": ko,
        })
        gw_rows.append({
            "player_id": 20, "round": r, "total_points": 5, "minutes": 85,
            "goals_scored": 0, "assists": 1, "clean_sheets": 0, "goals_conceded": 2,
            "own_goals": 0, "penalties_saved": 0, "penalties_missed": 0,
            "yellow_cards": 0, "red_cards": 0, "saves": 0, "bonus": 0, "bps": 18,
            "influence": 20.0, "creativity": 15.0, "threat": 25.0, "ict_index": 6.0,
            "expected_goals": 0.40, "expected_assists": 0.15,
            "starts": 1, "defensive_contribution": 2,
            "value": 6.5, "selected": 500_000, "was_home": False,
            "opponent_team": 1, "kickoff_time": ko,
        })
    gw_df = pd.DataFrame(gw_rows)
    return players, teams, fixtures, gw_df


# ── 1. ID Map: 1-to-1 uniqueness, team awareness, normalised overrides ───────

def test_id_map_team_aware_eliminates_cross_club_collisions():
    fpl_teams = pd.DataFrame([
        {"id": 1, "name": "Arsenal", "short_name": "ARS"},
        {"id": 4, "name": "Brentford", "short_name": "BRE"},
        {"id": 6, "name": "Chelsea", "short_name": "CHE"},
        {"id": 10, "name": "Fulham", "short_name": "FUL"},
        {"id": 15, "name": "Man City", "short_name": "MCI"},
    ])
    fpl_players = pd.DataFrame([
        {"id": 4, "first_name": "Gabriel", "second_name": "dos Santos Magalhães", "web_name": "Gabriel", "team": 1},
        {"id": 94, "first_name": "Kevin", "second_name": "Schade", "web_name": "Schade", "team": 4},
        {"id": 106, "first_name": "Igor Thiago", "second_name": "Nascimento Rodrigues", "web_name": "Thiago", "team": 4},
        {"id": 157, "first_name": "Estêvão", "second_name": "Almeida de Oliveira Gonçalves", "web_name": "Estêvão", "team": 6},
        {"id": 263, "first_name": "Kevin", "second_name": "Santos Lopes de Macedo", "web_name": "Kevin", "team": 10},
        {"id": 387, "first_name": "Nico", "second_name": "O'Reilly", "web_name": "O'Reilly", "team": 15},
    ])
    us_players = pd.DataFrame([
        {"id": 5613, "player_name": "Gabriel", "team_title": "Arsenal"},
        {"id": 9156, "player_name": "Kevin Schade", "team_title": "Brentford"},
        {"id": 14030, "player_name": "Kevin", "team_title": "Fulham"},
        {"id": 13222, "player_name": "Thiago", "team_title": "Brentford"},
        {"id": 13775, "player_name": "Estêvão", "team_title": "Chelsea"},
        {"id": 11592, "player_name": "Nico O&#039;Reilly", "team_title": "Manchester City"},
    ])

    id_map = build_id_map(fpl_players, us_players, fpl_teams=fpl_teams)
    by_uid = id_map.set_index("understat_id")

    assert id_map["fpl_id"].dropna().is_unique
    assert by_uid.loc[5613, "fpl_id"] == 4
    assert by_uid.loc[9156, "fpl_id"] == 94
    assert by_uid.loc[14030, "fpl_id"] == 263
    assert by_uid.loc[13222, "fpl_id"] == 106
    assert by_uid.loc[13775, "fpl_id"] == 157
    assert by_uid.loc[11592, "fpl_id"] == 387
    assert id_map["fpl_id"].isna().sum() == 0


def test_id_map_enforces_strict_1_to_1_on_fpl_id_collision():
    fpl_teams = pd.DataFrame([{"id": 1, "name": "Arsenal", "short_name": "ARS"}])
    fpl_players = pd.DataFrame([
        {"id": 10, "first_name": "Declan", "second_name": "Rice", "web_name": "Rice", "team": 1},
    ])
    # Two Understat rows competing for the same single FPL player
    us_players = pd.DataFrame([
        {"id": 100, "player_name": "Declan Rice", "team_title": "Arsenal"},
        {"id": 200, "player_name": "D. Rice", "team_title": "Arsenal"},
    ])

    id_map = build_id_map(fpl_players, us_players, fpl_teams=fpl_teams)
    matched = id_map[id_map["fpl_id"].notna()]
    assert len(matched) == 1
    assert matched.iloc[0]["understat_id"] == 100  # higher score wins
    assert id_map.set_index("understat_id").loc[200, "match_status"] == "no_match"


def test_build_or_update_id_map_preserves_valid_manual_entries():
    fpl_teams = pd.DataFrame([{"id": 1, "name": "Arsenal", "short_name": "ARS"}])
    fpl_players = pd.DataFrame([
        {"id": 55, "first_name": "Custom", "second_name": "Player", "web_name": "Custom", "team": 1},
    ])
    us_players = pd.DataFrame([
        {"id": 9999, "player_name": "Nickname XYZ", "team_title": "Arsenal"},
    ])
    existing = pd.DataFrame([{
        "understat_id": 9999, "understat_name": "Nickname XYZ",
        "fpl_id": 55, "fpl_name": "Custom Player",
        "match_score": 100.0, "match_status": "manual",
    }])

    updated = build_or_update_id_map(fpl_players, us_players, fpl_teams=fpl_teams, existing_map=existing)
    assert updated.iloc[0]["fpl_id"] == 55
    assert updated.iloc[0]["match_status"] == "manual"


def test_merge_data_excludes_review_and_deduplicates_fpl_id():
    players, teams, _, gw_df = _make_sample_pool(n_rounds=2)
    # Poisoned id_map: two rows share fpl_id=10, and one row is "review" for fpl_id=20
    id_map = pd.DataFrame([
        {"understat_id": 101, "fpl_id": 10, "match_score": 100.0, "match_status": "manual"},
        {"understat_id": 102, "fpl_id": 10, "match_score": 90.0, "match_status": "auto"},
        {"understat_id": 201, "fpl_id": 20, "match_score": 80.0, "match_status": "review"},
    ])
    us_matches = pd.DataFrame([
        {
            "understat_id": "101", "date": "2026-08-15", "xG": 0.5, "xA": 0.2,
            "shots": 3, "key_passes": 2, "npxG": 0.5, "xGChain": 0.7, "xGBuildup": 0.1, "time": 90,
        },
        {
            "understat_id": "201", "date": "2026-08-15", "xG": 9.9, "xA": 9.9,
            "shots": 99, "key_passes": 99, "npxG": 9.9, "xGChain": 9.9, "xGBuildup": 9.9, "time": 90,
        },
    ])

    merged = refresh_pipeline.merge_data(players, teams, gw_df, id_map=id_map, us_matches=us_matches)
    # Row count must exactly match gw_df (no fan-out doubling!)
    assert len(merged) == len(gw_df)
    # Player 20 ("review") must NOT receive understat_id 201's 99 shots
    p20 = merged[merged["player_id"] == 20]
    assert (p20["shots"] == 0.0).all()
    # Player 10 prefers FPL Opta expected_goals (0.65) over Understat xG (0.5)
    p10_r1 = merged[(merged["player_id"] == 10) & (merged["round"] == 1)].iloc[0]
    assert p10_r1["xG"] == pytest.approx(0.65)
    assert p10_r1["shots"] == pytest.approx(3.0)


# ── 2. Pipeline: Blank GW training safety, GW<=38 cap, Understat optional ────

def test_engineer_and_train_handles_blank_gw_without_nan_crash(tmp_path: Path):
    players, teams, fixtures, gw_df = _make_sample_pool(n_rounds=4)
    # Remove Player 20's round 2 row to simulate a mid-season Blank GW
    gw_df = gw_df[~((gw_df["player_id"] == 20) & (gw_df["round"] == 2))].reset_index(drop=True)
    # Understat completely absent (None)
    merged = refresh_pipeline.merge_data(players, teams, gw_df, id_map=None, us_matches=None)

    summary = refresh_pipeline.engineer_and_train(
        merged,
        fixtures,
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        predictions_dir=tmp_path / "predictions",
    )

    assert summary["trained"] is True
    assert summary["latest_gw"] == 4
    assert summary["predict_gw"] == 5
    assert (tmp_path / "predictions" / "gw5.parquet").exists()
    assert (tmp_path / "models" / "xgboost_model.json").exists()
    assert not (tmp_path / "models" / "shap_explainer.pkl").exists()


def test_engineer_and_train_caps_predict_gw_at_38(tmp_path: Path):
    players, teams, fixtures, gw_df = _make_sample_pool(final_gw=38)
    merged = refresh_pipeline.merge_data(players, teams, gw_df, id_map=None, us_matches=None)

    summary = refresh_pipeline.engineer_and_train(
        merged,
        fixtures,
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        predictions_dir=tmp_path / "predictions",
    )

    assert summary["latest_gw"] == 38
    assert summary["trained"] is True
    assert summary["predict_gw"] is None
    assert not (tmp_path / "predictions" / "gw39.parquet").exists()


def test_try_fetch_understat_falls_back_cleanly_on_error(tmp_path: Path, monkeypatch):
    players, teams, _, _ = _make_sample_pool(n_rounds=2)
    cached_matches = pd.DataFrame({"understat_id": ["1"], "date": ["2026-08-15"], "xG": [0.4]})
    cached_map = pd.DataFrame([{"understat_id": 1, "fpl_id": 10, "match_score": 100.0, "match_status": "auto"}])

    async def _boom(season: str):
        raise RuntimeError("405 Method Not Allowed")

    monkeypatch.setattr(refresh_pipeline, "_fetch_understat_league_async", _boom)

    us_players, us_matches, id_map, refreshed = refresh_pipeline.try_fetch_understat(
        players_df=players,
        teams_df=teams,
        season="2026",
        existing_id_map=cached_map,
        existing_us_matches=cached_matches,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
    )
    assert refreshed is False
    assert us_players is None
    assert len(us_matches) == len(cached_matches)
    assert len(id_map) == len(cached_map)


# ── 3. FPLPredictor: lazy SHAP, >=0 clipping, adaptive params, schema ────────

def test_predictor_lazy_shap_no_pkl_clip_and_missing_cols(tmp_path: Path):
    # Deliberately plant a stale feature_cols.json that train() must ignore
    (tmp_path / "feature_cols.json").write_text(json.dumps(["stale_nonexistent_col"]))

    rows = []
    for i in range(40):
        row = {col: float((i % 5) + 1) for col in MODEL_FEATURE_COLS}
        # Include negative target values to prove predict() clips >= 0.0
        row["pts_next_gw"] = -5.0 if i < 20 else 8.0
        rows.append(row)
    df = pd.DataFrame(rows)

    predictor = FPLPredictor(models_dir=tmp_path)
    predictor.train(df)
    assert predictor.feature_cols == MODEL_FEATURE_COLS
    assert predictor.explainer is None  # not eagerly built during train()

    predictor.save()
    assert (tmp_path / "xgboost_model.json").exists()
    assert (tmp_path / "feature_cols.json").exists()
    assert not (tmp_path / "shap_explainer.pkl").exists()

    loaded = FPLPredictor(models_dir=tmp_path).load()
    assert loaded.explainer is None  # not eagerly unpickled during load()

    # Predict with a subset of columns (missing optional features must default to 0.0)
    partial_df = df[MODEL_FEATURE_COLS[:5]].iloc[:10].copy()
    preds = loaded.predict(partial_df)
    assert (preds >= 0.0).all()

    # Lazily builds TreeExplainer on first explain() call
    exp = loaded.explain(partial_df.iloc[:2])
    assert loaded.explainer is not None
    assert exp.values.shape == (2, len(MODEL_FEATURE_COLS))


def test_predictor_adaptive_params_regularize_small_datasets():
    small = FPLPredictor._adaptive_params(1500)
    large = FPLPredictor._adaptive_params(15000)
    assert small["max_depth"] == 3
    assert small["max_depth"] < large["max_depth"]
    assert small["n_estimators"] < large["n_estimators"]
    assert small["min_child_weight"] > large["min_child_weight"]
    assert small["reg_lambda"] > large["reg_lambda"]


# ── 4. Client hardening & cold-start local rebuild ───────────────────────────

def test_fpl_client_finished_gw_checks_data_checked_and_falls_back():
    client = FPLClient(request_delay=0)
    events = pd.DataFrame([
        {"id": 1, "finished": True, "data_checked": True},
        {"id": 2, "finished": True, "data_checked": False},
        {"id": 3, "finished": False, "data_checked": False},
    ])
    assert client.get_latest_finished_gw(events) == 1

    # Graceful fallback when data_checked column is absent
    legacy_events = pd.DataFrame([
        {"id": 1, "finished": True},
        {"id": 2, "finished": True},
        {"id": 3, "finished": False},
    ])
    assert client.get_latest_finished_gw(legacy_events) == 2


def test_fpl_client_aborts_when_failure_rate_exceeds_threshold(monkeypatch):
    client = FPLClient(request_delay=0)

    def _fail_some(pid):
        if pid <= 3:
            raise requests.Timeout("timed out")
        return pd.DataFrame([{"player_id": pid, "round": 1, "total_points": 2}])

    monkeypatch.setattr(client, "get_player_history", _fail_some)
    # 3 / 10 = 30% > 15% -> must raise RuntimeError
    with pytest.raises(RuntimeError, match="Aborted FPL gameweek fetch"):
        client.get_all_gameweeks(list(range(1, 11)), log_every=0)


def test_fpl_client_extracts_opta_per_match_fields(monkeypatch):
    client = FPLClient(request_delay=0)
    monkeypatch.setattr(client, "_get", lambda ep: {
        "history": [{
            "round": 1, "total_points": 9, "minutes": 90, "value": 85,
            "expected_goals": "0.72", "expected_assists": "0.21",
            "expected_goal_involvements": "0.93", "expected_goals_conceded": "0.80",
            "starts": 1, "defensive_contribution": 11, "transfers_balance": 12500,
        }]
    })
    df = client.get_player_history(42)
    assert df.loc[0, "expected_goals"] == pytest.approx(0.72)
    assert df.loc[0, "expected_assists"] == pytest.approx(0.21)
    assert df.loc[0, "starts"] == 1
    assert df.loc[0, "defensive_contribution"] == 11
    assert df.loc[0, "value"] == pytest.approx(8.5)


def test_understat_client_uses_get_endpoints_and_filters_non_epl_matches(monkeypatch):
    calls: list[tuple[str, str | None]] = []

    async def _run():
        client = UnderstatClient(concurrency=2, request_delay=0)

        async def _fake_get(path: str, referer: str | None = None):
            calls.append((path, referer))
            if path.startswith("getLeagueData/EPL/"):
                return {
                    "players": [
                        {"id": "10", "player_name": "Star", "xG": "3.2", "xA": "1.1", "team_title": "Arsenal,Chelsea"},
                    ]
                }
            return {
                "matches": [
                    {"date": "2026-08-22", "season": "2026", "h_team": "Arsenal", "a_team": "Chelsea", "xG": "0.5", "xA": "0.1", "time": "90"},
                    {"date": "2026-08-29", "season": "2026", "h_team": "Juventus", "a_team": "Milan", "xG": "0.9", "xA": "0.0", "time": "90"},
                ]
            }

        monkeypatch.setattr(client, "_get", _fake_get)
        players = await client.get_league_players("2026")
        assert extract_epl_teams(players) == {"Arsenal", "Chelsea"}
        matches = await client.get_all_player_matches(["10"], season_filter="2026", log_every=0)
        return matches

    matches = asyncio.run(_run())
    assert calls[0][0] == "getLeagueData/EPL/2026"
    assert calls[0][1] == "https://understat.com/league/EPL/2026"
    assert calls[1][0] == "getPlayerData/10"
    # Serie A match (Juventus vs Milan) must be filtered out!
    assert len(matches) == 1
    assert matches.iloc[0]["h_team"] == "Arsenal"


def test_rebuild_from_local_data_cold_start_and_features_only(tmp_path: Path):
    # Cold start (empty dir after season rollover) must return False cleanly, never sys.exit(1)
    rebuilt = rebuild_from_local_data.rebuild(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
    )
    assert rebuilt is False

    # Populate minimal FPL parquets (no Understat files!) and verify --features-only
    players, teams, fixtures, gw_df = _make_sample_pool(n_rounds=3)
    raw = tmp_path / "raw"
    raw.mkdir()
    players.to_parquet(raw / "fpl_players.parquet", index=False)
    teams.to_parquet(raw / "fpl_teams.parquet", index=False)
    fixtures.to_parquet(raw / "fpl_fixtures.parquet", index=False)
    gw_df.to_parquet(raw / "fpl_gameweeks.parquet", index=False)

    rebuilt = rebuild_from_local_data.rebuild(
        features_only=True,
        raw_dir=raw,
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
    )
    assert rebuilt is True
    assert (tmp_path / "processed" / "features.parquet").exists()
    assert not (tmp_path / "models" / "xgboost_model.json").exists()


def test_FPLClient_uses_persistent_session_headers():
    client = FPLClient()
    assert isinstance(client._session, requests.Session)
    assert "Mozilla/5.0" in client._session.headers.get("User-Agent", "")
    assert client._session.headers.get("Accept") == "application/json"
    # Keep MagicMock referenced cleanly if needed — verify _get does not retry 404
    resp_404 = MagicMock()
    resp_404.status_code = 404
    resp_404.raise_for_status.side_effect = requests.HTTPError(response=resp_404)
    client._session.get = MagicMock(return_value=resp_404)
    with pytest.raises(requests.HTTPError):
        client._get("element-summary/999999/")
    assert client._session.get.call_count == 1
