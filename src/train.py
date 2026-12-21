"""End-to-end multi-season training pipeline for the NBA Player Archetype Explorer."""

from __future__ import annotations

import json
from typing import Any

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
from src.features import engineer_features, era_adjust_features
from src.fetch_data import collapse_traded_players, fetch_all_seasons, filter_qualifying_players
from src.similarity import find_twins
from src.visualize import (
    copy_figures,
    plot_archetype_heatmap,
    plot_cluster_selection,
    plot_pca_archetypes,
    plot_position_vs_archetype,
)


def run(force_fetch: bool = False) -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw, fetch_meta = fetch_all_seasons(force=force_fetch)
    collapsed = collapse_traded_players(raw)
    qualified = filter_qualifying_players(collapsed, MIN_GAMES, MIN_MPG)
    featured = engineer_features(qualified)
    featured, scaled = era_adjust_features(featured)
    featured = featured.sort_values(["SEASON", "PLAYER_NAME", "PLAYER_ID"]).reset_index(drop=True)
    # Recompute era-adjusted matrix after the stable sort.
    featured, scaled = era_adjust_features(featured)

    evaluations = evaluate_clusterings(scaled)
    selected = select_model(evaluations)
    labels = fit_selected(selected["algorithm"], selected["k"], scaled)
    labels = remap_labels_by_size(labels)

    centroids = cluster_centroids(scaled, labels)
    named = name_archetypes(centroids)
    exemplars = exemplar_players(featured, scaled, labels, centroids, n=5)
    pca = run_pca(scaled)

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

    unique_players = int(collapsed["PLAYER_ID"].fillna(collapsed["PLAYER_NAME"]).nunique())
    metrics: dict[str, Any] = {
        "dataset": {
            "season_start": fetch_meta.get("season_start"),
            "season_end": fetch_meta.get("season_end"),
            "n_seasons": fetch_meta.get("n_seasons"),
            "season": SEASON,
            "season_type": fetch_meta.get("season_type"),
            "source": fetch_meta.get("source"),
            "source_url_template": fetch_meta.get("source_url_template"),
            "raw_rows": int(len(raw)),
            "unique_player_seasons": int(len(collapsed)),
            "unique_players": unique_players,
            "qualifying_player_seasons": int(len(featured)),
            "qualifying_players": int(len(featured)),
            "min_games": MIN_GAMES,
            "min_mpg": MIN_MPG,
            "filter": f"GP >= {MIN_GAMES} and MPG >= {MIN_MPG}",
            "era_adjustment": "within-season z-scores of per-36 / rate features among qualifying player-seasons",
            "boundary_reason": (
                "1979-80 is the first NBA season with the three-point line. "
                "Basketball-Reference season totals from 1979-80 through 2025-26 "
                "include 3PA, STL, BLK, and TOV, so the style feature set stays comparable."
            ),
            "traded_player_seasons_qualifying": int(featured["TRADED"].sum())
            if "TRADED" in featured.columns
            else None,
        },
        "features": FEATURE_COLUMNS,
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
        "example_twins": {},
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
        }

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

    example_queries = [
        ("Nikola Jokić", "2025-26"),
        ("Stephen Curry", "2015-16"),
        ("LeBron James", "2012-13"),
        ("Michael Jordan", "1995-96"),
    ]
    for name, season in example_queries:
        hits = featured.index[
            (featured["PLAYER_NAME"] == name) & (featured["SEASON"] == season)
        ].tolist()
        if not hits:
            continue
        idx = int(hits[0])
        twins = find_twins(idx, featured, scaled, k=5, scope="all", include_same_player=False)
        metrics["example_twins"][f"{name} {season}"] = [
            {
                "player": twin["player"],
                "season": twin["season"],
                "similarity": twin["similarity"],
                "cosine": twin["cosine"],
                "euclidean": twin["euclidean"],
                "archetype": archetype_report[int(labels[twin["index"]])]["name"],
            }
            for twin in twins
        ]

    # PCA chart uses the latest season so labels stay readable; clustering is all-era.
    latest_mask = featured["SEASON"] == SEASON
    latest = featured.loc[latest_mask].reset_index(drop=True)
    latest_coords = pca["coords"][latest_mask.to_numpy()]
    latest_labels = labels[latest_mask.to_numpy()]
    latest_exemplars = exemplar_players(
        latest,
        scaled[latest_mask.to_numpy()],
        latest_labels,
        cluster_centroids(scaled[latest_mask.to_numpy()], latest_labels),
        n=5,
    )

    plot_cluster_selection(evaluations, FIGURES_DIR / "cluster_selection.png")
    plot_pca_archetypes(
        latest,
        latest_coords,
        latest_labels,
        {cid: info["name"] for cid, info in archetype_report.items()},
        latest_exemplars,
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
    featured_out.to_csv(REPORTS_DIR / "qualifying_player_seasons.csv", index=False)

    payload = build_explorer_payload(
        featured,
        scaled,
        labels,
        pca["coords"],
        archetype_report,
        metrics,
    )
    write_explorer_files(payload)

    print(f"Seasons: {fetch_meta.get('season_start')} to {fetch_meta.get('season_end')}")
    print(f"Source: {fetch_meta.get('source')}")
    print(
        f"Raw rows: {len(raw)} | Unique player-seasons: {len(collapsed)} | "
        f"Qualifying: {len(featured)}"
    )
    print(
        f"Selected: {selected['algorithm']} K={selected['k']} | "
        f"silhouette={selected['silhouette']:.4f} | "
        f"CH={selected['calinski_harabasz']:.2f} | "
        f"DB={selected['davies_bouldin']:.4f}"
    )
    for cluster_id, info in sorted(archetype_report.items()):
        stars = ", ".join(
            f"{ex['player']} ({ex.get('season', '')})" for ex in info["exemplars"][:3]
        )
        print(f"  [{cluster_id}] {info['name']} (n={info['count']}): {stars}")
    print(
        "PCA explained variance: "
        f"PC1={pca['explained_variance_ratio'][0]:.3f}, "
        f"PC2={pca['explained_variance_ratio'][1]:.3f}, "
        f"2D cumulative={pca['cumulative_2d']:.3f}"
    )
    for query, twins in metrics["example_twins"].items():
        pretty = ", ".join(f"{t['player']} {t['season']} ({t['similarity']}%)" for t in twins[:3])
        print(f"Twins for {query}: {pretty}")
    print(f"Wrote {metrics_path}")
    return metrics


def main() -> None:
    run(force_fetch=False)


if __name__ == "__main__":
    main()
