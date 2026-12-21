"""Per-36 features and within-season era adjustment."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, MIN_GAMES, MIN_MPG
from src.features import engineer_features, era_adjust_features
from src.fetch_data import collapse_traded_players, filter_qualifying_players

FIXTURE = Path(__file__).parent / "fixtures" / "sample_totals.csv"
QUALIFIED = Path(__file__).resolve().parents[1] / "reports" / "qualifying_player_seasons.csv"


def _featured_fixture() -> pd.DataFrame:
    raw = pd.read_csv(FIXTURE)
    if "SEASON" not in raw.columns:
        raw["SEASON"] = "2025-26"
    qualified = filter_qualifying_players(
        collapse_traded_players(raw), MIN_GAMES, MIN_MPG
    )
    return engineer_features(qualified)


def test_fixture_features_have_no_nan_or_inf():
    featured = _featured_fixture()
    block = featured[FEATURE_COLUMNS]
    assert not block.isna().any().any()
    assert np.isfinite(block.to_numpy(dtype=float)).all()


def test_per36_and_true_shooting_match_manual_formula():
    featured = _featured_fixture()
    jokic = featured[featured["PLAYER_NAME"] == "Nikola Jokić"].iloc[0]
    expected_pts36 = jokic["PTS"] / jokic["MIN"] * 36.0
    expected_ts = jokic["PTS"] / (2.0 * (jokic["FGA"] + 0.44 * jokic["FTA"]))
    expected_3pr = jokic["FG3A"] / jokic["FGA"]
    assert abs(jokic["PTS_per36"] - expected_pts36) < 1e-9
    assert abs(jokic["TS_pct"] - expected_ts) < 1e-9
    assert abs(jokic["three_point_rate"] - expected_3pr) < 1e-9


def test_era_adjustment_is_within_season_and_finite():
    frame = pd.read_csv(QUALIFIED)
    adjusted, matrix = era_adjust_features(frame)
    assert matrix.shape == (len(frame), len(FEATURE_COLUMNS))
    assert np.isfinite(matrix).all()
    for season, group in adjusted.groupby("SEASON"):
        means = group[[f"Z_{c}" for c in FEATURE_COLUMNS]].mean()
        assert np.allclose(means.to_numpy(dtype=float), 0.0, atol=1e-8), season


def test_full_qualifying_export_features_are_clean():
    frame = pd.read_csv(QUALIFIED)
    assert frame["SEASON"].nunique() == 47
    assert len(frame) >= 10000
    block = frame[FEATURE_COLUMNS]
    assert not block.isna().any().any()
    assert np.isfinite(block.to_numpy(dtype=float)).all()
