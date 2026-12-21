"""Clustering reproducibility and metric bounds on the historical matrix."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.cluster import evaluate_clusterings, fit_selected, select_model
from src.config import FEATURE_COLUMNS, K_RANGE, RANDOM_SEED
from src.features import era_adjust_features

QUALIFIED = Path(__file__).resolve().parents[1] / "reports" / "qualifying_player_seasons.csv"
METRICS = Path(__file__).resolve().parents[1] / "reports" / "metrics.json"


def _scaled():
    frame = pd.read_csv(QUALIFIED)
    _, scaled = era_adjust_features(frame)
    return frame, scaled


def test_kmeans_is_reproducible_with_fixed_seed():
    _, scaled = _scaled()
    sample = scaled[:1500]
    a = KMeans(n_clusters=7, n_init=10, random_state=RANDOM_SEED).fit_predict(sample)
    b = KMeans(n_clusters=7, n_init=10, random_state=RANDOM_SEED).fit_predict(sample)
    assert np.array_equal(a, b)


def test_selected_model_metrics_are_in_bounds():
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    selected = metrics["selected_model"]
    assert selected["k"] in set(K_RANGE)
    assert -1.0 <= selected["silhouette"] <= 1.0
    assert selected["calinski_harabasz"] > 0
    assert selected["davies_bouldin"] > 0
    _, scaled = _scaled()
    labels = fit_selected(selected["algorithm"], selected["k"], scaled)
    assert len(set(labels)) == selected["k"]
    sil = silhouette_score(scaled, labels)
    assert abs(sil - selected["silhouette"]) < 0.03


def test_evaluation_covers_three_algorithms_and_k_range():
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    rows = metrics["evaluations"]
    algorithms = {row["algorithm"] for row in rows}
    ks = {row["k"] for row in rows}
    assert algorithms == {"kmeans", "agglomerative", "gmm"}
    assert ks == set(K_RANGE)
    assert len(rows) == 21
    for row in rows:
        assert -1.0 <= row["silhouette"] <= 1.0
        assert row["calinski_harabasz"] > 0
        assert row["davies_bouldin"] > 0


def test_select_model_returns_valid_choice():
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    chosen = select_model(metrics["evaluations"])
    assert chosen["algorithm"] in {"kmeans", "agglomerative", "gmm"}
    assert chosen["k"] in set(K_RANGE)
    assert FEATURE_COLUMNS
