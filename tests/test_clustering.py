"""Clustering reproducibility and metric bounds."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.cluster import evaluate_clusterings, fit_selected, select_model
from src.config import FEATURE_COLUMNS, K_RANGE, RANDOM_SEED
from src.features import standardize_features

QUALIFIED = Path(__file__).resolve().parents[1] / "reports" / "qualifying_players.csv"
METRICS = Path(__file__).resolve().parents[1] / "reports" / "metrics.json"


def _scaled():
    frame = pd.read_csv(QUALIFIED)
    scaled, _ = standardize_features(frame)
    return frame, scaled


def test_kmeans_is_reproducible_with_fixed_seed():
    _, scaled = _scaled()
    a = KMeans(n_clusters=7, n_init=25, random_state=RANDOM_SEED).fit_predict(scaled)
    b = KMeans(n_clusters=7, n_init=25, random_state=RANDOM_SEED).fit_predict(scaled)
    assert np.array_equal(a, b)


def test_selected_fit_matches_reported_k():
    import json

    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    _, scaled = _scaled()
    labels = fit_selected(
        metrics["selected_model"]["algorithm"],
        metrics["selected_model"]["k"],
        scaled,
    )
    assert len(set(labels)) == metrics["selected_model"]["k"]
    sil = silhouette_score(scaled, labels)
    assert -1.0 <= sil <= 1.0
    assert abs(sil - metrics["selected_model"]["silhouette"]) < 0.02


def test_evaluation_covers_three_algorithms_and_k_range():
    _, scaled = _scaled()
    rows = evaluate_clusterings(scaled)
    algorithms = {row["algorithm"] for row in rows}
    ks = {row["k"] for row in rows}
    assert algorithms == {"kmeans", "agglomerative", "gmm"}
    assert ks == set(K_RANGE)
    assert len(rows) == 3 * len(list(K_RANGE))
    for row in rows:
        assert -1.0 <= row["silhouette"] <= 1.0
        assert row["calinski_harabasz"] > 0
        assert row["davies_bouldin"] > 0
        assert row["min_cluster_size"] >= 1


def test_select_model_returns_valid_metrics():
    _, scaled = _scaled()
    rows = evaluate_clusterings(scaled)
    chosen = select_model(rows)
    assert chosen["k"] in set(K_RANGE)
    assert chosen["algorithm"] in {"kmeans", "agglomerative", "gmm"}
    labels = fit_selected(chosen["algorithm"], chosen["k"], scaled)
    assert davies_bouldin_score(scaled, labels) > 0
    assert calinski_harabasz_score(scaled, labels) > 0
