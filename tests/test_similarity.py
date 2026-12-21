"""Statistical Twins: self-exclusion, score bounds, and symmetry."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import era_adjust_features
from src.similarity import find_twins, similarity_matrices, similarity_score

QUALIFIED = Path(__file__).resolve().parents[1] / "reports" / "qualifying_player_seasons.csv"


def _load():
    frame = pd.read_csv(QUALIFIED)
    _, scaled = era_adjust_features(frame)
    return frame, scaled


def test_distance_matrices_are_symmetric_with_zero_diagonal():
    frame, scaled = _load()
    sample = scaled[:400]
    mats = similarity_matrices(sample)
    assert np.allclose(mats["euclidean"], mats["euclidean"].T)
    assert np.allclose(mats["cosine"], mats["cosine"].T)
    assert np.allclose(np.diag(mats["euclidean"]), 0.0)
    assert np.allclose(np.diag(mats["cosine"]), 1.0, atol=1e-8)


def test_twins_exclude_self_and_own_seasons_by_default():
    frame, scaled = _load()
    idx = frame.index[
        (frame["PLAYER_NAME"] == "Nikola Jokić") & (frame["SEASON"] == "2025-26")
    ][0]
    twins = find_twins(int(idx), frame, scaled, k=5, include_same_player=False)
    assert len(twins) == 5
    query_id = frame.loc[idx, "PLAYER_ID"]
    for twin in twins:
        assert twin["player"] != "Nikola Jokić" or twin["season"] != "2025-26"
        assert twin["player_id"] != query_id
        assert 0.0 <= twin["similarity"] <= 100.0
        assert -1.0 <= twin["cosine"] <= 1.0
        assert twin["euclidean"] >= 0.0


def test_same_season_twins_stay_in_season():
    frame, scaled = _load()
    idx = frame.index[
        (frame["PLAYER_NAME"] == "Michael Jordan") & (frame["SEASON"] == "1995-96")
    ][0]
    twins = find_twins(int(idx), frame, scaled, k=5, scope="season")
    assert twins
    assert all(twin["season"] == "1995-96" for twin in twins)
    assert all(twin["player"] != "Michael Jordan" for twin in twins)


def test_similarity_score_bounds():
    assert 0.0 <= similarity_score(1.0, 0.0) <= 100.0
    assert 0.0 <= similarity_score(-1.0, 8.0) <= 100.0
    assert similarity_score(0.95, 0.4) > similarity_score(0.2, 3.0)


def test_twins_are_ranked_by_similarity_and_can_include_own_seasons():
    frame, scaled = _load()
    idx = frame.index[
        (frame["PLAYER_NAME"] == "LeBron James") & (frame["SEASON"] == "2012-13")
    ][0]
    twins = find_twins(int(idx), frame, scaled, k=5, include_same_player=False)
    scores = [twin["similarity"] for twin in twins]
    assert scores == sorted(scores, reverse=True)
    own = find_twins(int(idx), frame, scaled, k=8, include_same_player=True)
    assert any(twin["player_id"] == frame.loc[idx, "PLAYER_ID"] for twin in own)


def test_decade_twins_stay_in_requested_decade():
    frame, scaled = _load()
    idx = frame.index[
        (frame["PLAYER_NAME"] == "Stephen Curry") & (frame["SEASON"] == "2015-16")
    ][0]
    twins = find_twins(int(idx), frame, scaled, k=5, scope="decade", decade="1990s")
    from src.config import decade_label

    assert twins
    assert all(decade_label(twin["season"]) == "1990s" for twin in twins)
