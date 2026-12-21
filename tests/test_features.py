"""Per-36 and rate feature engineering must stay finite and well-defined."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, MIN_GAMES, MIN_MPG
from src.features import engineer_features, standardize_features
from src.fetch_data import collapse_traded_players, filter_qualifying_players

FIXTURE = Path(__file__).parent / "fixtures" / "sample_totals.csv"
QUALIFIED = Path(__file__).resolve().parents[1] / "reports" / "qualifying_players.csv"


def test_fixture_features_have_no_nan_or_inf():
    raw = pd.read_csv(FIXTURE)
    qualified = filter_qualifying_players(
        collapse_traded_players(raw), MIN_GAMES, MIN_MPG
    )
    featured = engineer_features(qualified)
    block = featured[FEATURE_COLUMNS]
    assert not block.isna().any().any()
    assert np.isfinite(block.to_numpy(dtype=float)).all()


def test_per36_and_true_shooting_match_manual_formula():
    raw = pd.read_csv(FIXTURE)
    qualified = filter_qualifying_players(
        collapse_traded_players(raw), MIN_GAMES, MIN_MPG
    )
    featured = engineer_features(qualified)
    jokic = featured[featured["PLAYER_NAME"] == "Nikola Jokić"].iloc[0]
    expected_pts36 = jokic["PTS"] / jokic["MIN"] * 36.0
    expected_ts = jokic["PTS"] / (2.0 * (jokic["FGA"] + 0.44 * jokic["FTA"]))
    expected_3pr = jokic["FG3A"] / jokic["FGA"]
    assert abs(jokic["PTS_per36"] - expected_pts36) < 1e-9
    assert abs(jokic["TS_pct"] - expected_ts) < 1e-9
    assert abs(jokic["three_point_rate"] - expected_3pr) < 1e-9


def test_full_qualifying_export_features_are_clean():
    frame = pd.read_csv(QUALIFIED)
    assert len(frame) >= 200
    block = frame[FEATURE_COLUMNS]
    assert not block.isna().any().any()
    assert np.isfinite(block.to_numpy(dtype=float)).all()
    scaled, pipeline = standardize_features(frame)
    assert scaled.shape == (len(frame), len(FEATURE_COLUMNS))
    assert np.isfinite(scaled).all()
    means = scaled.mean(axis=0)
    assert np.allclose(means, 0.0, atol=1e-8)
    assert "scaler" in pipeline.named_steps
