"""Nearest-neighbor similarity: symmetry of distances and self-exclusion."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import standardize_features
from src.similarity import nearest_neighbors, similarity_matrices

QUALIFIED = Path(__file__).resolve().parents[1] / "reports" / "qualifying_players.csv"


def test_distance_matrices_are_symmetric_with_zero_diagonal():
    frame = pd.read_csv(QUALIFIED)
    scaled, _ = standardize_features(frame)
    mats = similarity_matrices(scaled)
    eucl = mats["euclidean"]
    cosine = mats["cosine"]
    assert np.allclose(eucl, eucl.T)
    assert np.allclose(cosine, cosine.T)
    assert np.allclose(np.diag(eucl), 0.0)
    assert np.allclose(np.diag(cosine), 1.0, atol=1e-8)


def test_neighbors_exclude_self_and_return_five_players():
    frame = pd.read_csv(QUALIFIED)
    scaled, _ = standardize_features(frame)
    names = frame["PLAYER_NAME"].tolist()
    neighbors = nearest_neighbors(scaled, names, k=5, metric="euclidean")
    assert set(neighbors) == set(names)
    for name, rows in neighbors.items():
        assert len(rows) == 5
        neighbor_names = [row["player"] for row in rows]
        assert name not in neighbor_names
        assert len(set(neighbor_names)) == 5
        distances = [row["euclidean"] for row in rows]
        assert distances == sorted(distances)


def test_euclidean_distance_is_symmetric_for_named_pair():
    frame = pd.read_csv(QUALIFIED)
    scaled, _ = standardize_features(frame)
    names = frame["PLAYER_NAME"].tolist()
    mats = similarity_matrices(scaled)
    i = names.index("Nikola Jokić")
    j = names.index("Stephen Curry")
    assert mats["euclidean"][i, j] == mats["euclidean"][j, i]
    assert mats["cosine"][i, j] == mats["cosine"][j, i]
    assert mats["euclidean"][i, j] > 0
