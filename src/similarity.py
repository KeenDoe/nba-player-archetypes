"""Statistical Twins lookup in era-adjusted feature space."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

from src.config import decade_label


def similarity_matrices(scaled: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "euclidean": euclidean_distances(scaled),
        "cosine": cosine_similarity(scaled),
    }


def similarity_score(cosine: float, euclidean: float) -> float:
    """Map cosine similarity to a 0-100 score, with a light distance penalty."""
    cosine_pct = max(0.0, min(1.0, (cosine + 1.0) / 2.0)) * 100.0
    distance_pct = 100.0 / (1.0 + max(euclidean, 0.0))
    return round(0.7 * cosine_pct + 0.3 * distance_pct, 1)


def find_twins(
    query_index: int,
    frame: pd.DataFrame,
    scaled: np.ndarray,
    k: int = 5,
    scope: str = "all",
    decade: str | None = None,
    include_same_player: bool = False,
) -> list[dict[str, Any]]:
    """Return top-k Statistical Twins for one player-season."""
    if query_index < 0 or query_index >= len(frame):
        raise IndexError("query_index is out of range")

    query = frame.iloc[query_index]
    query_vec = scaled[query_index : query_index + 1]
    cosine = cosine_similarity(query_vec, scaled)[0]
    euclidean = euclidean_distances(query_vec, scaled)[0]

    candidates: list[tuple[float, float, int]] = []
    for i in range(len(frame)):
        if i == query_index:
            continue
        row = frame.iloc[i]
        same_player = (
            str(row.get("PLAYER_ID") or row["PLAYER_NAME"])
            == str(query.get("PLAYER_ID") or query["PLAYER_NAME"])
        )
        if same_player and not include_same_player:
            continue
        if scope == "season" and str(row["SEASON"]) != str(query["SEASON"]):
            continue
        if scope == "decade":
            target_decade = decade or decade_label(str(query["SEASON"]))
            if decade_label(str(row["SEASON"])) != target_decade:
                continue
        candidates.append((float(cosine[i]), float(euclidean[i]), i))

    ranked = []
    for cosine_i, euclidean_i, idx in candidates:
        ranked.append(
            (
                similarity_score(float(cosine_i), float(euclidean_i)),
                float(cosine_i),
                float(euclidean_i),
                idx,
            )
        )
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    twins = []
    for score, cosine_i, euclidean_i, idx in ranked[:k]:
        row = frame.iloc[idx]
        twins.append(
            {
                "index": int(idx),
                "player": str(row["PLAYER_NAME"]),
                "season": str(row["SEASON"]),
                "player_id": None if pd.isna(row.get("PLAYER_ID")) else str(row.get("PLAYER_ID")),
                "cosine": float(cosine_i),
                "euclidean": float(euclidean_i),
                "similarity": float(score),
            }
        )
    return twins


def nearest_neighbors(
    scaled: np.ndarray,
    names: list[str],
    k: int = 5,
    metric: str = "euclidean",
) -> dict[str, list[dict[str, float | str]]]:
    """Legacy helper used by older tests: neighbors keyed by display name."""
    matrices = similarity_matrices(scaled)
    result: dict[str, list[dict[str, float | str]]] = {}
    dist = matrices["euclidean"]
    sim = matrices["cosine"]
    for i, name in enumerate(names):
        order = np.argsort(dist[i]) if metric == "euclidean" else np.argsort(-sim[i])
        neighbors = []
        for j in order:
            if j == i:
                continue
            neighbors.append(
                {
                    "player": names[j],
                    "index": int(j),
                    "euclidean": float(dist[i, j]),
                    "cosine": float(sim[i, j]),
                }
            )
            if len(neighbors) == k:
                break
        result[name] = neighbors
    return result
