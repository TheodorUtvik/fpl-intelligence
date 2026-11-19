"""
Tests for src/features/engineer.py — temporal alignment (zero future leakage,
zero 1-GW blind gap), opponent defensive strength at inference, Blank/Double GW
handling, per-90 floor/clip, FPL Opta primary + Understat fallback, and
preservation of actuals (`total_points`, `minutes`).
"""

import pandas as pd
import pytest

from src.features.engineer import FeatureEngineer

STAT_COLS = [
    "total_points", "minutes", "goals_scored", "assists", "clean_sheets",
    "goals_conceded", "own_goals", "penalties_saved", "penalties_missed",
    "yellow_cards", "red_cards", "saves", "bonus", "bps",
    "influence", "creativity", "threat", "ict_index",
    "xG", "xA", "shots", "key_passes", "npxG", "xGChain", "xGBuildup", "us_minutes",
]


def _build_dataset(
    points_a: list[int],
    points_b: list[int],
    scores: list[tuple[int, int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a minimal structurally valid (merged_df, fixtures_df) pair:
    two players on two different teams, team 1 vs team 2 every round.
    `points_a`/`points_b` set each player's total_points for rounds 1..N.
    """
    n_rounds = len(points_a)
    assert len(points_b) == n_rounds

    fixtures_rows = []
    for r in range(1, n_rounds + 2):
        home, away = (1, 2) if r % 2 == 1 else (2, 1)
        if scores is not None and r <= len(scores):
            h_score, a_score = scores[r - 1]
        else:
            # Asymmetric scores so team 1 and team 2 concede differently
            h_score, a_score = (3, 0) if home == 1 else (0, 2)
        fixtures_rows.append({
            "event": r, "team_h": home, "team_a": away,
            "team_h_difficulty": 3, "team_a_difficulty": 3,
            "team_h_score": h_score if r <= n_rounds else None,
            "team_a_score": a_score if r <= n_rounds else None,
            "finished": r <= n_rounds,
            "kickoff_time": pd.Timestamp("2026-08-01", tz="UTC") + pd.Timedelta(days=7 * (r - 1)),
        })
    fixtures_df = pd.DataFrame(fixtures_rows)

    def _rows(player_id, web_name, team, points):
        rows = []
        for i, pts in enumerate(points):
            r = i + 1
            row = {
                "player_id": player_id, "web_name": web_name, "position": "MID", "team": team,
                "round": r,
                "kickoff_time": fixtures_df.loc[fixtures_df["event"] == r, "kickoff_time"].iloc[0],
                "total_points": pts, "minutes": 90,
                "value": 5.0, "selected": 1000, "now_cost": 5.0,
            }
            for col in STAT_COLS:
                row.setdefault(col, 0.0)
            rows.append(row)
        return rows

    merged_df = pd.DataFrame(_rows(1, "Player A", 1, points_a) + _rows(2, "Player B", 2, points_b))
    return merged_df, fixtures_df


def test_gw1_is_kept_with_valid_features_and_gw2_target():
    """With the double-shift blind gap fixed, GW1 has valid features known
    after GW1 finishes and targets GW2 points (zero future leakage)."""
    merged_df, fixtures_df = _build_dataset([2, 6, 4, 5], [1, 1, 1, 1])
    features = FeatureEngineer().fit_transform(merged_df, fixtures_df)

    gw1 = features[(features["player_id"] == 1) & (features["round"] == 1)].iloc[0]
    assert gw1["rolling_pts_3gw"] == pytest.approx(2.0)
    assert gw1["pts_next_gw"] == pytest.approx(6.0)


def test_last_gw_kept_with_null_target_and_actuals_preserved():
    """The final round per player must stay in the output with null
    pts_next_gw for inference, and actual total_points/minutes must be preserved."""
    merged_df, fixtures_df = _build_dataset([2, 3, 4, 5], [1, 1, 1, 1])
    features = FeatureEngineer().fit_transform(merged_df, fixtures_df)

    assert "total_points" in features.columns
    assert "minutes" in features.columns

    last_row = features[(features["player_id"] == 1) & (features["round"] == 4)]
    assert len(last_row) == 1
    assert last_row["pts_next_gw"].isna().all()
    assert last_row["total_points"].iloc[0] == pytest.approx(5.0)
    assert last_row["minutes"].iloc[0] == pytest.approx(90.0)


def test_no_blind_gap_and_no_future_leakage():
    """Row `round == N` predicts GW N+1 (`pts_next_gw`):
      - Round 2's features MUST NOT see Round 3's 100-pt haul (zero future leakage).
      - Round 3's features MUST include Round 3's 100-pt haul (zero 1-GW blind gap).
    """
    merged_df, fixtures_df = _build_dataset([2, 3, 100, 5], [1, 1, 1, 1])
    features = FeatureEngineer().fit_transform(merged_df, fixtures_df)

    round2 = features[(features["player_id"] == 1) & (features["round"] == 2)].iloc[0]
    assert round2["pts_next_gw"] == pytest.approx(100.0)
    assert round2["rolling_pts_3gw"] == pytest.approx(2.5)  # mean(2, 3) — no GW3 leakage

    round3 = features[(features["player_id"] == 1) & (features["round"] == 3)].iloc[0]
    assert round3["pts_next_gw"] == pytest.approx(5.0)
    assert round3["rolling_pts_3gw"] == pytest.approx((2 + 3 + 100) / 3)  # GW3 included immediately


def test_opp_goals_conceded_avg_is_non_constant_at_inference():
    """At inference (`round == latest_gw`), opponent rolling goals conceded
    must reflect finished matches up to `latest_gw`, NOT constant median."""
    # Team 1 concedes 0 every game; Team 2 concedes 3 when away (r=1,3) and 2 at home (r=2,4)
    merged_df, fixtures_df = _build_dataset([2, 3, 4, 5], [1, 2, 3, 4])
    features = FeatureEngineer().fit_transform(merged_df, fixtures_df)

    inf = features[features["round"] == 4].set_index("player_id")
    # Player 1 (team 1) faces team 2 in GW5 -> team 2 conceded (3,2,3,2) avg = 2.5
    # Player 2 (team 2) faces team 1 in GW5 -> team 1 conceded (0,0,0,0) avg = 0.0
    assert inf.loc[1, "opp_goals_conceded_avg"] == pytest.approx(2.5)
    assert inf.loc[2, "opp_goals_conceded_avg"] == pytest.approx(0.0)
    assert inf["opp_goals_conceded_avg"].std() > 0


def test_n_fixtures_next_handles_bgw_sgw_dgw():
    """n_fixtures_next and has_fixture must distinguish Blank (0), Single (1), and Double (2) GWs."""
    merged_df, fixtures_df = _build_dataset([2, 3, 4], [1, 2, 3])
    # Remove GW2 fixture for team 1 & 2 (Blank GW2), add a second GW4 fixture for team 1 vs 2 (DGW4)
    fixtures_df = fixtures_df[fixtures_df["event"] != 2].copy()
    dgw_extra = pd.DataFrame([{
        "event": 4, "team_h": 1, "team_a": 2,
        "team_h_difficulty": 2, "team_a_difficulty": 4,
        "team_h_score": None, "team_a_score": None,
        "finished": False,
        "kickoff_time": pd.Timestamp("2026-08-25", tz="UTC"),
    }])
    fixtures_df = pd.concat([fixtures_df, dgw_extra], ignore_index=True)

    features = FeatureEngineer().fit_transform(merged_df, fixtures_df)
    p1 = features[features["player_id"] == 1].set_index("round")

    # Round 1 -> next is GW2 (Blank)
    assert p1.loc[1, "has_fixture"] == 0
    assert p1.loc[1, "n_fixtures_next"] == 0
    # Round 2 -> next is GW3 (Single)
    assert p1.loc[2, "has_fixture"] == 1
    assert p1.loc[2, "n_fixtures_next"] == 1
    # Round 3 -> next is GW4 (Double)
    assert p1.loc[3, "has_fixture"] == 1
    assert p1.loc[3, "n_fixtures_next"] == 2


def test_blank_gw_reindexing_prevents_target_skip_and_keeps_latest_gw_inference():
    """
    If Player 1 misses GW2 (mid-season Blank GW) and Player 2 misses GW4
    (final-round Blank GW):
      - Player 1's round 1 pts_next_gw must be 0.0 (GW2 blank), NOT GW3's 12 pts!
      - Player 2 must still have an inference row at round 4 (latest_gw)!
    """
    merged_df, fixtures_df = _build_dataset([4, 99, 12, 6], [3, 5, 7, 88])
    # Drop Player 1's GW2 row (mid-season blank) and Player 2's GW4 row (latest_gw blank)
    merged_df = merged_df[
        ~((merged_df["player_id"] == 1) & (merged_df["round"] == 2))
        & ~((merged_df["player_id"] == 2) & (merged_df["round"] == 4))
    ].reset_index(drop=True)

    features = FeatureEngineer().fit_transform(merged_df, fixtures_df)

    p1 = features[features["player_id"] == 1].set_index("round")
    assert list(p1.index) == [1, 2, 3, 4]
    assert p1.loc[1, "pts_next_gw"] == pytest.approx(0.0)   # GW2 blank, NOT GW3's 12
    assert p1.loc[2, "total_points"] == pytest.approx(0.0)
    assert p1.loc[2, "pts_next_gw"] == pytest.approx(12.0)  # GW3's actual 12

    p2 = features[features["player_id"] == 2].set_index("round")
    assert 4 in p2.index  # still present for GW5 inference!
    assert pd.isna(p2.loc[4, "pts_next_gw"])
    assert p2.loc[4, "blank_gw_flag"] == 1


def test_per_90_floor_and_upper_clip():
    """Players with < 30 rolling minutes must get 0.0 per-90 (no division explosion),
    and extreme per-90 rates with >= 30 minutes are clipped at 25.0."""
    merged_df, fixtures_df = _build_dataset([1, 1], [10, 10])
    # Player 1: 2-minute cameo with 1 shot and 1 key pass -> < 30 min -> 0.0
    merged_df.loc[merged_df["player_id"] == 1, "minutes"] = 2
    merged_df.loc[merged_df["player_id"] == 1, "shots"] = 1
    merged_df.loc[merged_df["player_id"] == 1, "key_passes"] = 1
    # Player 2: 30 minutes with 20 shots -> raw rate 60/90 -> clipped to 25.0
    merged_df.loc[(merged_df["player_id"] == 2) & (merged_df["round"] == 1), "minutes"] = 30
    merged_df.loc[(merged_df["player_id"] == 2) & (merged_df["round"] == 1), "shots"] = 20

    features = FeatureEngineer().fit_transform(merged_df, fixtures_df)
    p1_r1 = features[(features["player_id"] == 1) & (features["round"] == 1)].iloc[0]
    assert p1_r1["shots_per_90"] == pytest.approx(0.0)
    assert p1_r1["key_passes_per_90"] == pytest.approx(0.0)

    p2_r1 = features[(features["player_id"] == 2) & (features["round"] == 1)].iloc[0]
    assert p2_r1["shots_per_90"] == pytest.approx(25.0)


def test_fpl_opta_primary_with_understat_fallback_and_native_rolling_stats():
    """FPL native expected_goals/expected_assists take precedence when non-null,
    falling back to Understat xG/xA when null; native BPS/saves/starts/defcon
    rolling features and chance_of_playing_next_round are populated."""
    merged_df, fixtures_df = _build_dataset([5, 6], [2, 3])
    merged_df["xG"] = 0.2
    merged_df["xA"] = 0.1
    # Provide FPL Opta on round 1 only, leave round 2 null to verify fallback
    merged_df["expected_goals"] = [0.9, None, 0.4, None]
    merged_df["expected_assists"] = [0.5, None, 0.3, None]
    merged_df["bps"] = [30, 20, 10, 10]
    merged_df["saves"] = [0, 0, 4, 2]
    merged_df["starts"] = [1, 1, 1, 0]
    merged_df["defensive_contribution"] = [8, 12, 2, 4]

    features = FeatureEngineer().fit_transform(merged_df, fixtures_df)
    p1 = features[features["player_id"] == 1].set_index("round")
    assert p1.loc[1, "rolling_xg_3gw"] == pytest.approx(0.9)   # Opta preferred
    assert p1.loc[2, "rolling_xg_3gw"] == pytest.approx(0.55)  # mean(0.9 Opta, 0.2 Understat fallback)
    assert p1.loc[2, "rolling_bps_3gw"] == pytest.approx(25.0)
    assert p1.loc[2, "rolling_starts_3gw"] == pytest.approx(1.0)
    assert p1.loc[2, "rolling_defcon_3gw"] == pytest.approx(10.0)
    assert p1.loc[2, "chance_of_playing_next_round"] == pytest.approx(100.0)


def test_aggregate_player_round_collapses_duplicate_fixture_rows():
    """A double-gameweek player with two raw rows for the same (player_id, round)
    must collapse to exactly one row summing counting stats."""
    merged_df, fixtures_df = _build_dataset([2, 3, 4, 5], [1, 1, 1, 1])

    dup = merged_df[(merged_df["player_id"] == 1) & (merged_df["round"] == 2)].copy()
    dup["total_points"] = 6
    merged_df = pd.concat([merged_df, dup], ignore_index=True)

    features = FeatureEngineer().fit_transform(merged_df, fixtures_df)
    round2_rows = features[(features["player_id"] == 1) & (features["round"] == 2)]
    assert len(round2_rows) == 1
    assert round2_rows["total_points"].iloc[0] == pytest.approx(9.0)
