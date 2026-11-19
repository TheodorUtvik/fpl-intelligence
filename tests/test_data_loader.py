"""
Tests for app/data_loader.py: cold-start safety, mtime-aware caching,
DGW calibration aggregation, GW 38 capping, snapshot loading, and positional MAE.
"""

from pathlib import Path

import pandas as pd
import pytest

import app.data_loader as dl


@pytest.fixture
def empty_data_dirs(tmp_path: Path, monkeypatch):
    """Point every data_loader path constant at empty directories, and
    clear all lru_caches before and after so no test contaminates another."""
    (tmp_path / "raw").mkdir()
    (tmp_path / "processed").mkdir()
    (tmp_path / "predictions").mkdir()
    (tmp_path / "models").mkdir()

    monkeypatch.setattr(dl, "ROOT", tmp_path)
    monkeypatch.setattr(dl, "RAW", tmp_path / "raw")
    monkeypatch.setattr(dl, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(dl, "PREDICTIONS", tmp_path / "predictions")
    monkeypatch.setattr(dl, "MODELS", tmp_path / "models")

    dl.clear_caches()
    yield
    dl.clear_caches()


def test_load_features_returns_empty_when_missing(empty_data_dirs):
    features = dl.load_features()
    assert features.empty


def test_get_latest_gw_returns_zero_sentinel_when_no_data(empty_data_dirs):
    assert dl.get_latest_gw() == 0


def test_get_predictor_returns_none_when_no_model(empty_data_dirs):
    assert dl.get_predictor() is None


def test_predictions_available_is_false_when_no_data(empty_data_dirs):
    assert dl.predictions_available() is False


def test_get_players_with_predictions_returns_empty_correctly_shaped(empty_data_dirs):
    pool = dl.get_players_with_predictions()
    assert pool.empty
    assert list(pool.columns) == dl.POOL_COLUMNS


def test_get_available_players_returns_empty_without_crashing(empty_data_dirs):
    assert dl.get_available_players().empty


def test_get_features_for_player_returns_empty_without_crashing(empty_data_dirs):
    assert dl.get_features_for_player(123).empty


def test_season_identity_uses_gw1_utc_fixture_year(empty_data_dirs):
    pd.DataFrame({
        "event": [1, 1, 2],
        "kickoff_time": ["2026-08-21T19:00:00Z", None, "2027-01-05T12:00:00Z"],
    }).to_parquet(dl.RAW / "fpl_fixtures.parquet")
    assert dl.get_current_season() == "2026-27"


def test_missing_gw1_does_not_guess_season(empty_data_dirs):
    assert dl.get_current_season() is None
    assert dl.get_current_prediction_gw() == 0
    assert dl.get_predict_gw() == 0


def test_get_predict_gw_caps_at_38(empty_data_dirs, monkeypatch):
    monkeypatch.setattr(dl, "get_latest_gw", lambda: 38)
    assert dl.get_predict_gw() == 38
    assert dl.get_current_prediction_gw() == 38

    monkeypatch.setattr(dl, "get_latest_gw", lambda: 37)
    assert dl.get_predict_gw() == 38

    monkeypatch.setattr(dl, "get_latest_gw", lambda: 0)
    assert dl.get_predict_gw() == 0


def test_current_metadata_prices_and_unforecast_players_preserved(empty_data_dirs, monkeypatch):
    pd.DataFrame({
        "id": [1, 2], "element_type": [1, 3], "web_name": ["Keeper", "New signing"],
        "team": [1, 2], "status": ["i", "a"], "now_cost": [7.8, 4.5],
    }).to_parquet(dl.RAW / "fpl_players.parquet")
    pd.DataFrame({"id": [1, 2], "short_name": ["ONE", "TWO"]}).to_parquet(dl.RAW / "fpl_teams.parquet")
    pd.DataFrame({
        "player_id": [1], "round": [5], "value": [7.5], "games_played": [4],
        "rolling_pts_3gw": [3], "rolling_xg_3gw": [0], "rolling_xa_3gw": [0],
        "ownership_pct": [1], "fdr_next": [2],
    }).to_parquet(dl.PROCESSED / "features.parquet")

    class Predictor:
        def predict(self, df):
            return [6.0] * len(df)

    monkeypatch.setattr(dl, "get_predictor", lambda: Predictor())
    monkeypatch.setattr(dl, "completeness_threshold", lambda counts: 1)
    pool = dl.get_players_with_predictions().set_index("player_id")
    assert pool.loc[1, "now_cost"] == 7.8
    assert pool.loc[1, "status"] == "i"
    assert pool.loc[1, "predicted_pts"] == 6
    assert bool(pool.loc[1, "prediction_available"])
    assert pool.loc[2, "predicted_pts"] == 0
    assert not bool(pool.loc[2, "prediction_available"])
    assert pool.loc[2, "now_cost"] == 4.5
    assert set(pool.reset_index().columns) == set(dl.POOL_COLUMNS)
    assert dl.get_current_prediction_gw() == 6
    assert dl.get_available_players().empty


def test_metadata_still_usable_without_a_model(empty_data_dirs):
    pd.DataFrame({
        "id": [1], "element_type": [1], "web_name": ["Keeper"],
        "team": [1], "status": ["a"], "now_cost": [4.5],
    }).to_parquet(dl.RAW / "fpl_players.parquet")
    pool = dl.get_players_with_predictions()
    assert len(pool) == 1
    assert pool.iloc[0].predicted_pts == 0
    assert not pool.iloc[0].prediction_available
    assert dl.predictions_available() is False
    assert dl.get_available_players().empty


def test_loaders_return_defensive_copies_and_refresh_on_mtime(empty_data_dirs):
    teams_path = dl.RAW / "fpl_teams.parquet"
    pd.DataFrame({"id": [1], "name": ["Arsenal"], "short_name": ["ARS"]}).to_parquet(teams_path)

    first = dl.load_teams()
    first["short_name"] = "MUTATED"
    assert dl.load_teams().iloc[0]["short_name"] == "ARS"

    # Writing new data with a different size invalidates the mtime/size signature automatically.
    pd.DataFrame({
        "id": [1, 2],
        "name": ["Arsenal", "Liverpool"],
        "short_name": ["ARS", "LIV"],
    }).to_parquet(teams_path)
    refreshed = dl.load_teams()
    assert len(refreshed) == 2
    assert set(refreshed["short_name"]) == {"ARS", "LIV"}


def test_load_predictions_for_gw_avoids_team_name_collisions_and_attaches_status(empty_data_dirs):
    pd.DataFrame({
        "id": [1, 2], "element_type": [3, 4], "web_name": ["Salah", "Haaland"],
        "team": [1, 2], "status": ["d", "a"], "now_cost": [12.5, 14.0],
    }).to_parquet(dl.RAW / "fpl_players.parquet")
    pd.DataFrame({"id": [1, 2], "short_name": ["LIV", "MCI"]}).to_parquet(dl.RAW / "fpl_teams.parquet")
    pd.DataFrame({
        "player_id": [1, 2],
        "web_name": ["Salah", "Haaland"],
        "position": ["MID", "FWD"],
        "team": [1, 2],
        "team_name": ["LIV", "MCI"],
        "value": [12.5, 14.0],
        "predicted_pts": [7.2, 8.1],
    }).to_parquet(dl.PREDICTIONS / "gw5.parquet")

    snap = dl.load_predictions_for_gw(5).set_index("player_id")
    assert "team_name" in snap.columns
    assert "team_name_x" not in snap.columns
    assert "team_name_y" not in snap.columns
    assert snap.loc[1, "team_name"] == "LIV"
    assert snap.loc[1, "status"] == "d"
    assert snap.loc[2, "status"] == "a"


@pytest.fixture
def archived_season(tmp_path: Path, monkeypatch):
    """A synthetic archived season (data/archive/2025-26/) plus an empty
    live season, matching the real repo shape after a rollover."""
    (tmp_path / "raw").mkdir()
    (tmp_path / "predictions").mkdir()
    archive_raw = tmp_path / "data" / "archive" / "2025-26" / "raw"
    archive_pred = tmp_path / "data" / "archive" / "2025-26" / "predictions"
    archive_raw.mkdir(parents=True)
    archive_pred.mkdir(parents=True)

    pd.DataFrame({
        "player_id": [1, 2, 3, 1, 2, 3],
        "round":     [5, 5, 5, 6, 6, 6],
        "total_points": [10, 0, 4, 2, 6, 0],
        "minutes":      [90, 0, 90, 90, 90, 0],  # player 2 didn't play GW5, player 3 didn't play GW6
    }).to_parquet(archive_raw / "fpl_gameweeks.parquet", index=False)

    pd.DataFrame({
        "player_id": [1, 2, 3],
        "web_name": ["A", "B", "C"],
        "position": ["MID", "DEF", "FWD"],
        "predicted_pts": [3.0, 1.0, 2.0],
    }).to_parquet(archive_pred / "gw5.parquet", index=False)
    pd.DataFrame({
        "player_id": [1, 2, 3],
        "web_name": ["A", "B", "C"],
        "position": ["MID", "DEF", "FWD"],
        "predicted_pts": [1.0, 4.0, 2.5],
    }).to_parquet(archive_pred / "gw6.parquet", index=False)

    monkeypatch.setattr(dl, "ROOT", tmp_path)
    monkeypatch.setattr(dl, "RAW", tmp_path / "raw")
    monkeypatch.setattr(dl, "PREDICTIONS", tmp_path / "predictions")
    dl.clear_caches()
    yield
    dl.clear_caches()


def test_get_season_calibration_matches_predictions_to_actuals(archived_season):
    df = dl.get_season_calibration("2025-26")
    # Player 2 (0 min GW5) and player 3 (0 min GW6) are filtered out by the
    # minutes > 0 guard; the remaining 4 rows should have correct diffs.
    assert len(df) == 4
    gw5_p1 = df[(df["predict_gw"] == 5) & (df["player_id"] == 1)].iloc[0]
    assert gw5_p1["actual_pts"] == 10
    assert gw5_p1["predicted_pts"] == pytest.approx(3.0)
    assert gw5_p1["diff"] == pytest.approx(7.0)


def test_get_season_calibration_aggregates_dgw_rows(empty_data_dirs):
    # Player 1 plays twice in GW33 (6 pts + 8 pts = 14 pts, 90 + 90 min).
    # Player 2 plays twice in GW33 (0 min + 45 min, 0 + 3 pts = 3 pts).
    # Player 3 has two 0-minute entries and must be excluded.
    pd.DataFrame({
        "player_id":    [1,  1,  2,  2,  3,  3],
        "round":        [33, 33, 33, 33, 33, 33],
        "total_points": [6,  8,  0,  3,  0,  0],
        "minutes":      [90, 90, 0,  45, 0,  0],
    }).to_parquet(dl.RAW / "fpl_gameweeks.parquet", index=False)
    pd.DataFrame({
        "player_id": [1, 2, 3],
        "web_name": ["DoubleStar", "SubAppear", "Unused"],
        "position": ["MID", "DEF", "GKP"],
        "predicted_pts": [9.0, 2.5, 1.0],
    }).to_parquet(dl.PREDICTIONS / "gw33.parquet", index=False)

    cal = dl.get_season_calibration("current")
    assert len(cal) == 2
    p1 = cal[cal["player_id"] == 1].iloc[0]
    assert p1["actual_pts"] == 14
    assert p1["diff"] == pytest.approx(5.0)
    p2 = cal[cal["player_id"] == 2].iloc[0]
    assert p2["actual_pts"] == 3
    assert p2["diff"] == pytest.approx(0.5)


def test_get_positional_mae_computes_per_position_and_falls_back(archived_season):
    mae = dl.get_positional_mae("2025-26")
    # MID (p1): |10-3|=7, |2-1|=1 -> mean 4.0
    # DEF (p2): |6-4|=2 -> mean 2.0
    # FWD (p3): |4-2|=2 -> mean 2.0
    assert mae == {"DEF": 2.0, "MID": 4.0, "FWD": 2.0}
    assert dl.get_positional_mae("current") == {}
    assert dl.get_positional_mae("1999-00") == {}


def test_get_season_calibration_unknown_season_returns_empty(archived_season):
    assert dl.get_season_calibration("1999-00").empty


def test_get_calibration_season_options_excludes_empty_current(archived_season):
    options = dl.get_calibration_season_options()
    values = [o["value"] for o in options]
    assert "2025-26" in values
    assert "current" not in values  # empty live season has no snapshots yet
