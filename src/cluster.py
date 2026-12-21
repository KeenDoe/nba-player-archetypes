"""Clustering model selection, PCA, and data-grounded archetype naming."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from src.config import (
    FEATURE_COLUMNS,
    GMM_N_INIT,
    K_RANGE,
    KMEANS_N_INIT,
    RANDOM_SEED,
)

# Candidate labels scored from centroid z-score profiles. Names are assigned
# after inspecting which statistical signature each cluster actually has.
ARCHETYPE_CATALOG: list[dict[str, Any]] = [
    {
        "name": "Primary Shot Creators",
        "blurb": "High-usage engines who create shots, score, and live with the ball.",
        "weights": {
            "PTS_per36": 1.3,
            "FGA_per36": 1.2,
            "AST_per36": 1.1,
            "TOV_per36": 0.8,
            "FTA_per36": 0.6,
            "USG_proxy": 1.0,
        },
    },
    {
        "name": "High-Volume Scorers",
        "blurb": "Shot-heavy perimeter scorers who generate points more than they run the offense.",
        "weights": {
            "PTS_per36": 1.2,
            "FGA_per36": 1.2,
            "FG3A_per36": 0.7,
            "FTA_per36": 0.45,
            "AST_per36": -0.15,
            "DREB_per36": -0.45,
            "BLK_per36": -0.5,
        },
    },
    {
        "name": "Secondary Playmakers",
        "blurb": "Connectors and table-setters with strong assist rates and only average scoring load.",
        "weights": {
            "AST_per36": 1.5,
            "AST_to_TOV": 1.1,
            "PTS_per36": -0.35,
            "FGA_per36": -0.25,
            "DREB_per36": -0.3,
            "BLK_per36": -0.35,
        },
    },
    {
        "name": "3-and-D Wings",
        "blurb": "Low-usage wings who space the floor and defend the perimeter.",
        "weights": {
            "three_point_rate": 1.2,
            "FG3A_per36": 0.8,
            "STL_per36": 0.9,
            "PTS_per36": -0.7,
            "FGA_per36": -0.6,
            "AST_per36": -0.45,
            "OREB_per36": -0.35,
        },
    },
    {
        "name": "Two-Way Wings",
        "blurb": "Versatile wings who mix scoring, boards, and defensive activity.",
        "weights": {
            "STL_per36": 0.8,
            "DREB_per36": 0.45,
            "PTS_per36": 0.35,
            "BLK_per36": 0.25,
            "three_point_rate": 0.3,
            "AST_per36": -0.15,
        },
    },
    {
        "name": "Stretch Forwards",
        "blurb": "Frontcourt spacers who take threes without abandoning the glass.",
        "weights": {
            "FG3A_per36": 1.0,
            "three_point_rate": 0.9,
            "DREB_per36": 0.55,
            "OREB_per36": 0.25,
            "AST_per36": -0.35,
            "BLK_per36": 0.15,
        },
    },
    {
        "name": "Two-Way Frontcourt",
        "blurb": "Versatile bigs and forwards who rebound, protect the rim, and score at a near-average clip.",
        "weights": {
            "DREB_per36": 1.15,
            "BLK_per36": 0.85,
            "OREB_per36": 0.4,
            "PTS_per36": 0.15,
            "three_point_rate": -0.15,
            "AST_per36": -0.35,
            "STL_per36": -0.2,
        },
    },
    {
        "name": "Rim-Protecting Bigs",
        "blurb": "Paint anchors defined by blocks, defensive rebounds, and interior play.",
        "weights": {
            "BLK_per36": 1.5,
            "DREB_per36": 1.1,
            "OREB_per36": 0.7,
            "three_point_rate": -1.0,
            "FG3A_per36": -0.9,
            "AST_per36": -0.35,
            "FT_rate": 0.25,
        },
    },
    {
        "name": "Playmaking Bigs",
        "blurb": "Hub bigs who rebound and initiate offense from the elbows or post.",
        "weights": {
            "AST_per36": 1.2,
            "DREB_per36": 1.0,
            "OREB_per36": 0.5,
            "TOV_per36": 0.4,
            "PTS_per36": 0.45,
            "three_point_rate": -0.2,
        },
    },
    {
        "name": "Interior Finishers",
        "blurb": "Roll-and-cut bigs who finish inside, crash the glass, and rarely shoot threes.",
        "weights": {
            "OREB_per36": 1.2,
            "DREB_per36": 0.8,
            "TS_pct": 0.7,
            "FT_rate": 0.45,
            "three_point_rate": -1.1,
            "FG3A_per36": -1.0,
            "AST_per36": -0.4,
            "PTS_per36": -0.15,
        },
    },
    {
        "name": "Energy Bigs",
        "blurb": "Physical frontcourt players who rebound, foul, and do dirty work.",
        "weights": {
            "OREB_per36": 1.0,
            "PF_per36": 1.0,
            "DREB_per36": 0.7,
            "BLK_per36": 0.45,
            "PTS_per36": -0.55,
            "AST_per36": -0.4,
            "three_point_rate": -0.6,
        },
    },
    {
        "name": "Floor Spacers",
        "blurb": "Off-ball shooters with high three-point rates, modest free-throw volume, and below-average creation.",
        "weights": {
            "three_point_rate": 1.35,
            "FG3A_per36": 1.05,
            "FTA_per36": -0.85,
            "FT_rate": -0.8,
            "AST_per36": -0.4,
            "OREB_per36": -0.45,
            "TOV_per36": -0.45,
            "PTS_per36": -0.25,
        },
    },
    {
        "name": "Movement Shooters",
        "blurb": "Off-ball spacers whose value is three-point volume more than creation.",
        "weights": {
            "FG3A_per36": 1.3,
            "three_point_rate": 1.2,
            "AST_per36": -0.5,
            "OREB_per36": -0.55,
            "BLK_per36": -0.45,
            "FTA_per36": -0.35,
        },
    },
    {
        "name": "Defensive Specialists",
        "blurb": "Low-usage defenders whose steal and block rates outrun their scoring.",
        "weights": {
            "STL_per36": 1.2,
            "BLK_per36": 0.7,
            "PTS_per36": -1.0,
            "FGA_per36": -0.9,
            "AST_per36": -0.3,
        },
    },
]


def _fit_labels(algorithm: str, k: int, scaled: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    extra: dict[str, Any] = {}
    if algorithm == "kmeans":
        model = KMeans(
            n_clusters=k,
            n_init=KMEANS_N_INIT,
            random_state=RANDOM_SEED,
            max_iter=500,
        )
        labels = model.fit_predict(scaled)
        extra["inertia"] = float(model.inertia_)
        extra["n_iter"] = int(model.n_iter_)
    elif algorithm == "agglomerative":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = model.fit_predict(scaled)
    elif algorithm == "gmm":
        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=GMM_N_INIT,
            random_state=RANDOM_SEED,
            max_iter=400,
        )
        labels = model.fit_predict(scaled)
        extra["bic"] = float(model.bic(scaled))
        extra["aic"] = float(model.aic(scaled))
        extra["converged"] = bool(model.converged_)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return labels, extra


def evaluate_clusterings(scaled: np.ndarray) -> list[dict[str, Any]]:
    """Score K-Means, Ward agglomerative, and GMM for every K in range."""
    rows: list[dict[str, Any]] = []
    for algorithm in ("kmeans", "agglomerative", "gmm"):
        for k in K_RANGE:
            labels, extra = _fit_labels(algorithm, k, scaled)
            n_labels = len(set(labels))
            if n_labels < 2:
                continue
            row = {
                "algorithm": algorithm,
                "k": int(k),
                "silhouette": float(silhouette_score(scaled, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(scaled, labels)),
                "davies_bouldin": float(davies_bouldin_score(scaled, labels)),
                "n_clusters_found": int(n_labels),
                "min_cluster_size": int(pd.Series(labels).value_counts().min()),
                "max_cluster_size": int(pd.Series(labels).value_counts().max()),
            }
            row.update(extra)
            rows.append(row)
    return rows


def _interpretability_score(row: dict[str, Any]) -> float:
    """Balance internal validity with usable basketball cluster sizes."""
    k = row["k"]
    k_bonus = 0.04 if 6 <= k <= 8 else (0.01 if k in {5, 9} else 0.0)
    size_penalty = 0.0
    if row["min_cluster_size"] < 8:
        size_penalty += 0.08
    if row["min_cluster_size"] < 5:
        size_penalty += 0.12
    # Prefer slightly tighter Davies-Bouldin and higher silhouette.
    return (
        1.6 * row["silhouette"]
        + 0.0008 * row["calinski_harabasz"]
        - 0.12 * row["davies_bouldin"]
        + k_bonus
        - size_penalty
    )


def select_model(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the most interpretable high-quality (algorithm, K) pair."""
    ranked = sorted(evaluations, key=_interpretability_score, reverse=True)
    # Keep the search inside the requested interpretable band when quality is close.
    band = [row for row in ranked if 6 <= row["k"] <= 8 and row["min_cluster_size"] >= 8]
    chosen = band[0] if band else ranked[0]
    chosen = dict(chosen)
    chosen["selection_score"] = float(_interpretability_score(chosen))
    chosen["selection_rule"] = (
        "Maximize a composite of silhouette, Calinski-Harabasz, and Davies-Bouldin, "
        "with a preference for K=6–8 and a penalty for clusters smaller than 8 players."
    )
    return chosen


def fit_selected(algorithm: str, k: int, scaled: np.ndarray) -> np.ndarray:
    labels, _ = _fit_labels(algorithm, k, scaled)
    return labels


def cluster_centroids(scaled: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(scaled, columns=FEATURE_COLUMNS)
    frame["cluster"] = labels
    centroids = frame.groupby("cluster")[FEATURE_COLUMNS].mean()
    centroids.index = centroids.index.astype(int)
    return centroids.sort_index()


def _centroid_score(centroid: pd.Series, weights: dict[str, float]) -> float:
    score = 0.0
    usage = (
        centroid.get("FGA_per36", 0.0)
        + 0.44 * centroid.get("FTA_per36", 0.0)
        + centroid.get("TOV_per36", 0.0)
    )
    for feature, weight in weights.items():
        if feature == "USG_proxy":
            score += weight * float(usage)
        else:
            score += weight * float(centroid.get(feature, 0.0))
    return score


def _profile_scores(centroid: pd.Series) -> dict[str, float]:
    """Score basketball roles directly from a cluster's z-score centroid."""
    z = centroid
    return {
        "Primary Shot Creators": (
            1.3 * z["PTS_per36"]
            + 1.2 * z["FTA_per36"]
            + 1.0 * z["AST_per36"]
            + 0.7 * z["TOV_per36"]
            + 0.5 * z["FGA_per36"]
        ),
        "High-Volume Scorers": (
            1.2 * z["PTS_per36"]
            + 1.2 * z["FGA_per36"]
            + 0.6 * z["FG3A_per36"]
            - 0.5 * z["DREB_per36"]
            - 0.4 * z["AST_per36"]
            - 0.3 * max(z["FTA_per36"] - 1.0, 0.0)
        ),
        "Secondary Playmakers": (
            1.5 * z["AST_per36"]
            + 1.0 * z["AST_to_TOV"]
            - 0.6 * z["PTS_per36"]
            - 0.4 * z["DREB_per36"]
        ),
        "Floor Spacers": (
            1.4 * z["three_point_rate"]
            + 0.9 * z["FG3A_per36"]
            - 0.8 * z["FTA_per36"]
            - 0.5 * z["AST_per36"]
            - 0.4 * z["OREB_per36"]
        ),
        "Defensive Specialists": (
            1.4 * z["STL_per36"]
            + 0.5 * z["PF_per36"]
            - 1.1 * z["PTS_per36"]
            - 0.8 * z["FGA_per36"]
        ),
        "Low-Usage Role Players": (
            -1.0 * z["PTS_per36"]
            - 0.8 * z["FGA_per36"]
            - 0.7 * z["AST_per36"]
            - 0.4 * z["TS_pct"]
            + 0.2 * z["PF_per36"]
        ),
        "Scoring Bigs": (
            1.1 * z["PTS_per36"]
            + 1.0 * z["FTA_per36"]
            + 0.9 * z["DREB_per36"]
            + 0.6 * z["OREB_per36"]
            - 0.8 * z["three_point_rate"]
            - 0.3 * z["AST_per36"]
        ),
        "Rim-Protecting Bigs": (
            1.3 * z["BLK_per36"]
            + 1.2 * z["OREB_per36"]
            + 0.8 * z["DREB_per36"]
            - 1.2 * z["three_point_rate"]
            - 0.6 * z["FG3A_per36"]
        ),
        "Two-Way Frontcourt": (
            1.2 * z["DREB_per36"]
            + 0.7 * z["BLK_per36"]
            + 0.3 * z["OREB_per36"]
            - 0.8 * abs(z["PTS_per36"])
            - 0.7 * abs(z["three_point_rate"])
            - 0.3 * z["AST_per36"]
        ),
        "Stretch Forwards": (
            1.0 * z["FG3A_per36"]
            + 0.8 * z["three_point_rate"]
            + 0.6 * z["DREB_per36"]
            - 0.3 * z["AST_per36"]
        ),
        "Interior Finishers": (
            1.1 * z["OREB_per36"]
            + 0.8 * z["TS_pct"]
            + 0.5 * z["FT_rate"]
            - 1.0 * z["three_point_rate"]
            - 0.4 * z["AST_per36"]
        ),
    }


def name_archetypes(centroids: pd.DataFrame) -> dict[int, dict[str, Any]]:
    """Assign unique basketball names by matching centroid z-score signatures."""
    catalog = {entry["name"]: entry for entry in ARCHETYPE_CATALOG}
    blurbs = {
        "Primary Shot Creators": "High-usage engines who create shots, draw fouls, and live with the ball.",
        "High-Volume Scorers": "Shot-heavy perimeter scorers who generate points more than they run the offense.",
        "Secondary Playmakers": "Connectors and table-setters with strong assist rates and only average scoring load.",
        "Floor Spacers": "Off-ball shooters with high three-point rates, modest free-throw volume, and below-average creation.",
        "Defensive Specialists": "Low-usage defenders whose steal rates and physicality outrun their scoring.",
        "Low-Usage Role Players": "Below-average usage wings and forwards whose scoring, creation, and efficiency sit under the season mean.",
        "Scoring Bigs": "Frontcourt scorers who rebound, draw fouls, and finish inside more than they space the floor.",
        "Rim-Protecting Bigs": "Interior bigs who finish at the rim, crash the offensive glass, and protect the paint.",
        "Two-Way Frontcourt": "Versatile bigs and forwards who rebound, protect the rim, and score at a near-average clip.",
        "Stretch Forwards": "Frontcourt spacers who take threes without abandoning the glass.",
        "Interior Finishers": "Roll-and-cut bigs who finish inside, crash the glass, and rarely shoot threes.",
    }
    for name, entry in catalog.items():
        blurbs.setdefault(name, entry["blurb"])

    pairs: list[tuple[float, int, str]] = []
    for cluster_id in centroids.index.astype(int):
        scores = _profile_scores(centroids.loc[cluster_id])
        for name, score in scores.items():
            pairs.append((float(score), int(cluster_id), name))
    pairs.sort(reverse=True)

    assignment: dict[int, dict[str, Any]] = {}
    used_clusters: set[int] = set()
    used_names: set[str] = set()
    for score, cluster_id, name in pairs:
        if cluster_id in used_clusters or name in used_names:
            continue
        assignment[cluster_id] = {
            "name": name,
            "blurb": blurbs[name],
            "match_score": float(score),
        }
        used_clusters.add(cluster_id)
        used_names.add(name)
        if len(used_clusters) == len(centroids):
            break

    for cluster_id in centroids.index.astype(int):
        if int(cluster_id) not in assignment:
            assignment[int(cluster_id)] = {
                "name": f"Archetype {int(cluster_id) + 1}",
                "blurb": "A residual cluster whose profile did not match a named catalog role.",
                "match_score": 0.0,
            }
    return assignment


def exemplar_players(
    frame: pd.DataFrame,
    scaled: np.ndarray,
    labels: np.ndarray,
    centroids: pd.DataFrame,
    n: int = 5,
) -> dict[int, list[dict[str, Any]]]:
    """Representative players: near the centroid, then ranked by minutes."""
    exemplars: dict[int, list[dict[str, Any]]] = {}
    minutes = frame["MIN"].to_numpy(dtype=float)
    names = frame["PLAYER_NAME"].tolist()
    for cluster_id, centroid in centroids.iterrows():
        idx = np.where(labels == cluster_id)[0]
        diffs = scaled[idx] - centroid.to_numpy(dtype=float)
        dist = np.linalg.norm(diffs, axis=1)
        # Keep the inner half of the cluster so exemplars stay on-profile,
        # then prefer players with larger rotation minutes.
        cutoff = np.quantile(dist, 0.55) if len(dist) >= 6 else dist.max()
        core = np.where(dist <= cutoff)[0]
        if len(core) < n:
            core = np.argsort(dist)[: max(n, len(dist))]
        order = core[np.lexsort((dist[core], -minutes[idx][core]))]
        chosen = []
        for rank in order[:n]:
            player_i = int(idx[rank])
            chosen.append(
                {
                    "player": names[player_i],
                    "season": str(frame.iloc[player_i].get("SEASON", "")),
                    "distance_to_centroid": float(dist[rank]),
                    "minutes": float(minutes[player_i]),
                    "team": str(frame.iloc[player_i]["TEAM_ABBREVIATION"]),
                    "pos": str(frame.iloc[player_i].get("POS", "")),
                }
            )
        exemplars[int(cluster_id)] = chosen
    return exemplars


def run_pca(scaled: np.ndarray) -> dict[str, Any]:
    pca3 = PCA(n_components=3, random_state=RANDOM_SEED)
    coords = pca3.fit_transform(scaled)
    loadings = pd.DataFrame(
        pca3.components_.T,
        index=FEATURE_COLUMNS,
        columns=["PC1", "PC2", "PC3"],
    )
    explained = pca3.explained_variance_ratio_
    return {
        "coords": coords,
        "loadings": loadings,
        "explained_variance_ratio": [float(x) for x in explained],
        "cumulative_2d": float(explained[0] + explained[1]),
        "cumulative_3d": float(explained.sum()),
        "singular_values": [float(x) for x in pca3.singular_values_],
    }


def remap_labels_by_size(labels: np.ndarray) -> np.ndarray:
    """Relabel clusters so 0 is the largest group for stable reporting."""
    counts = pd.Series(labels).value_counts()
    mapping = {int(old): new for new, old in enumerate(counts.index.tolist())}
    return np.array([mapping[int(x)] for x in labels], dtype=int)
