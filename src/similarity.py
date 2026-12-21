"""Nearest-neighbor player similarity in standardized feature space."""

from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances


def similarity_matrices(scaled: np.ndarray) -> dict[str, np.ndarray]:
    euclidean = euclidean_distances(scaled)
    cosine = cosine_similarity(scaled)
    return {"euclidean": euclidean, "cosine": cosine}


def nearest_neighbors(
    scaled: np.ndarray,
    names: list[str],
    k: int = 5,
    metric: str = "euclidean",
) -> dict[str, list[dict[str, float | str]]]:
    """Return top-k neighbors per player, excluding the player themself."""
    matrices = similarity_matrices(scaled)
    if metric not in matrices:
        raise ValueError(f"Unsupported similarity metric: {metric}")

    n = len(names)
    result: dict[str, list[dict[str, float | str]]] = {}
    if metric == "euclidean":
        dist = matrices["euclidean"]
        for i, name in enumerate(names):
            order = np.argsort(dist[i])
            neighbors = []
            for j in order:
                if j == i:
                    continue
                neighbors.append(
                    {
                        "player": names[j],
                        "index": int(j),
                        "euclidean": float(dist[i, j]),
                        "cosine": float(matrices["cosine"][i, j]),
                    }
                )
                if len(neighbors) == k:
                    break
            result[name] = neighbors
    else:
        sim = matrices["cosine"]
        for i, name in enumerate(names):
            order = np.argsort(-sim[i])
            neighbors = []
            for j in order:
                if j == i:
                    continue
                neighbors.append(
                    {
                        "player": names[j],
                        "index": int(j),
                        "euclidean": float(matrices["euclidean"][i, j]),
                        "cosine": float(sim[i, j]),
                    }
                )
                if len(neighbors) == k:
                    break
            result[name] = neighbors
    if len(result) != n:
        raise RuntimeError("Neighbor map is missing players.")
    return result
