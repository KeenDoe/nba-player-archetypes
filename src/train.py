"""End-to-end training pipeline for the NBA Player Archetype Explorer."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.cluster import (
    cluster_centroids,
    evaluate_clusterings,
    exemplar_players,
    fit_selected,
    name_archetypes,
    remap_labels_by_size,
    run_pca,
    select_model,
)
from src.config import (
    DOCS_DIR,
    DOCS_FIGURES_DIR,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MIN_GAMES,
    MIN_MPG,
    REPORTS_DIR,
    SEASON,
)
from src.export_docs import build_explorer_payload, write_explorer_files
from src.features import engineer_features, standardize_features
from src.fetch_data import collapse_traded_players, fetch_raw_totals, filter_qualifying_players
from src.similarity import nearest_neighbors
from src.visualize import (
    copy_figures,
    plot_archetype_heatmap,
    plot_cluster_selection,
    plot_pca_archetypes,
    plot_position_vs_archetype,
)


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records"))


def run(force_fetch: bool = False) -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw, fetch_meta = fetch_raw_totals(force=force_fetch)
    collapsed = collapse_traded_players(raw)
    qualified = filter_qualifying_players(collapsed, MIN_GAMES, MIN_MPG)
    featured = engineer_features(qualified)
    featured = featured.sort_values(["PLAYER_NAME", "PLAYER_ID"]).reset_index(drop=True)

    scaled, scaler = standardize_features(featured)
    evaluations = evaluate_clusterings(scaled)
    selected = select_model(evaluations)
    labels = fit_selected(selected["algorithm"], selected["k"], scaled)
    labels = remap_labels_by_size(labels)

    centroids = cluster_centroids(scaled, labels)
    named = name_archetypes(centroids)
    exemplars = exemplar_players(featured, scaled, labels, centroids, n=5)
    pca = run_pca(scaled)
    names = featured["PLAYER_NAME"].tolist()
    neighbors = nearest_neighbors(scaled, names, k=5, metric="euclidean")

    archetype_report: dict[int, dict[str, Any]] = {}
    for cluster_id, info in named.items():
        count = int((labels == cluster_id).sum())
        archetype_report[cluster_id] = {
            "name": info["name"],
            "blurb": info["blurb"],
            "match_score": info["match_score"],
            "count": count,
            "exemplars": exemplars[cluster_id],
            "centroid_zscores": {
                feat: float(centroids.loc[cluster_id, feat]) for feat in FEATURE_COLUMNS
            },
        }

    scaler_step = scaler.named_steps["scaler"]
    metrics: dict[str, Any] = {
        "dataset": {
            "season": SEASON,
            "season_type": fetch_meta.get("season_type"),
            "source": fetch_meta.get("source"),
            "source_url": fetch_meta.get("source_url"),
            "raw_rows": int(len(raw)),
            "unique_players": int(collapsed["PLAYER_NAME"].nunique()),
            "qualifying_players": int(len(featured)),
            "min_games": MIN_GAMES,
            "min_mpg": MIN_MPG,
            "filter": f"GP >= {MIN_GAMES} and MPG >= {MIN_MPG}",
            "traded_players_qualifying": int(featured["TRADED"].sum()) if "TRADED" in featured.columns else None,
        },
        "features": FEATURE_COLUMNS,
        "scaler": {
            "mean": {feat: float(mean) for feat, mean in zip(FEATURE_COLUMNS, scaler_step.mean_)},
            "scale": {feat: float(scale) for feat, scale in zip(FEATURE_COLUMNS, scaler_step.scale_)},
        },
        "evaluations": evaluations,
        "selected_model": {
            **selected,
            "silhouette": float(selected["silhouette"]),
            "calinski_harabasz": float(selected["calinski_harabasz"]),
            "davies_bouldin": float(selected["davies_bouldin"]),
        },
        "competing_best_by_algorithm": {},
        "archetypes": {str(k): v for k, v in archetype_report.items()},
        "pca": {
            "explained_variance_ratio": pca["explained_variance_ratio"],
            "cumulative_2d": pca["cumulative_2d"],
            "cumulative_3d": pca["cumulative_3d"],
            "loadings": {
                feat: {
                    "PC1": float(pca["loadings"].loc[feat, "PC1"]),
                    "PC2": float(pca["loadings"].loc[feat, "PC2"]),
                    "PC3": float(pca["loadings"].loc[feat, "PC3"]),
                }
                for feat in FEATURE_COLUMNS
            },
        },
        "player_assignments": [
            {
                "player": featured.loc[i, "PLAYER_NAME"],
                "player_id": None if pd.isna(featured.loc[i, "PLAYER_ID"]) else str(featured.loc[i, "PLAYER_ID"]),
                "team": featured.loc[i, "TEAM_ABBREVIATION"],
                "pos": None if pd.isna(featured.loc[i, "POS"]) else str(featured.loc[i, "POS"]),
                "cluster": int(labels[i]),
                "archetype": archetype_report[int(labels[i])]["name"],
                "pca": [float(pca["coords"][i, 0]), float(pca["coords"][i, 1]), float(pca["coords"][i, 2])],
            }
            for i in range(len(featured))
        ],
    }

    eval_df = pd.DataFrame(evaluations)
    for algorithm in ("kmeans", "agglomerative", "gmm"):
        subset = eval_df[eval_df["algorithm"] == algorithm]
        best = subset.sort_values(["silhouette", "calinski_harabasz"], ascending=[False, False]).iloc[0]
        metrics["competing_best_by_algorithm"][algorithm] = {
            "k": int(best["k"]),
            "silhouette": float(best["silhouette"]),
            "calinski_harabasz": float(best["calinski_harabasz"]),
            "davies_bouldin": float(best["davies_bouldin"]),
            "inertia": None if pd.isna(best.get("inertia")) else float(best["inertia"]) if "inertia" in best else None,
        }

    # Also record the selected K for every algorithm so the README can compare apples to apples.
    selected_k = int(selected["k"])
    metrics["selected_k_comparison"] = {}
    for algorithm in ("kmeans", "agglomerative", "gmm"):
        row = eval_df[(eval_df["algorithm"] == algorithm) & (eval_df["k"] == selected_k)].iloc[0]
        metrics["selected_k_comparison"][algorithm] = {
            "k": selected_k,
            "silhouette": float(row["silhouette"]),
            "calinski_harabasz": float(row["calinski_harabasz"]),
            "davies_bouldin": float(row["davies_bouldin"]),
        }

    plot_cluster_selection(evaluations, FIGURES_DIR / "cluster_selection.png")
    plot_pca_archetypes(
        featured,
        pca["coords"],
        labels,
        {cid: info["name"] for cid, info in archetype_report.items()},
        exemplars,
        pca["explained_variance_ratio"],
        FIGURES_DIR / "pca_archetypes.png",
    )
    plot_archetype_heatmap(
        centroids,
        {cid: info["name"] for cid, info in archetype_report.items()},
        FIGURES_DIR / "archetype_heatmap.png",
    )
    plot_position_vs_archetype(
        featured,
        labels,
        {cid: info["name"] for cid, info in archetype_report.items()},
        FIGURES_DIR / "position_vs_archetype.png",
    )
    copy_figures(FIGURES_DIR, DOCS_FIGURES_DIR)

    metrics_path = REPORTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    featured_out = featured.copy()
    featured_out["cluster"] = labels
    featured_out["archetype"] = [archetype_report[int(c)]["name"] for c in labels]
    featured_out["PC1"] = pca["coords"][:, 0]
    featured_out["PC2"] = pca["coords"][:, 1]
    featured_out["PC3"] = pca["coords"][:, 2]
    featured_out.to_csv(REPORTS_DIR / "qualifying_players.csv", index=False)

    payload = build_explorer_payload(
        featured,
        scaled,
        labels,
        pca["coords"],
        neighbors,
        archetype_report,
        metrics,
    )
    write_explorer_files(payload)

    print(f"Season: {SEASON}")
    print(f"Source: {fetch_meta.get('source')} ({fetch_meta.get('source_url')})")
    print(f"Raw rows: {len(raw)} | Unique players: {len(collapsed)} | Qualifying: {len(featured)}")
    print(
        f"Selected: {selected['algorithm']} K={selected['k']} | "
        f"silhouette={selected['silhouette']:.4f} | "
        f"CH={selected['calinski_harabasz']:.2f} | "
        f"DB={selected['davies_bouldin']:.4f}"
    )
    for cluster_id, info in sorted(archetype_report.items()):
        stars = ", ".join(ex["player"] for ex in info["exemplars"][:3])
        print(f"  [{cluster_id}] {info['name']} (n={info['count']}): {stars}")
    print(
        "PCA explained variance: "
        f"PC1={pca['explained_variance_ratio'][0]:.3f}, "
        f"PC2={pca['explained_variance_ratio'][1]:.3f}, "
        f"2D cumulative={pca['cumulative_2d']:.3f}"
    )
    print(f"Wrote {metrics_path}")
    return metrics


def main() -> None:
    run(force_fetch=False)


if __name__ == "__main__":
    main()
