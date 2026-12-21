"""Export a compact static explorer payload for GitHub Pages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DOCS_DIR, FEATURE_COLUMNS, FEATURE_LABELS, decade_label


def _round_list(values: np.ndarray | list[float], digits: int = 2) -> list[float]:
    return [round(float(v), digits) for v in values]


def build_explorer_payload(
    frame: pd.DataFrame,
    scaled: np.ndarray,
    labels: np.ndarray,
    coords: np.ndarray,
    archetypes: dict[int, dict[str, Any]],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    seasons = sorted(frame["SEASON"].astype(str).unique().tolist())
    players = []
    for i, row in frame.iterrows():
        players.append(
            [
                str(row.get("PLAYER_ID") or row["PLAYER_NAME"]),
                str(row["PLAYER_NAME"]),
                str(row["SEASON"]),
                str(row["TEAM_ABBREVIATION"]),
                None if pd.isna(row.get("POS")) else str(row.get("POS")),
                None if pd.isna(row.get("AGE")) else int(row["AGE"]),
                int(row["GP"]),
                round(float(row["MPG"]), 1),
                round(float(row["PPG"]), 1),
                round(float(row["RPG"]), 1),
                round(float(row["APG"]), 1),
                1 if bool(row.get("TRADED", False)) else 0,
                int(labels[i]),
                round(float(coords[i, 0]), 2),
                round(float(coords[i, 1]), 2),
                *_round_list(row[FEATURE_COLUMNS].to_numpy(dtype=float), 2),
                *_round_list(scaled[i], 2),
            ]
        )

    return {
        "meta": metrics["dataset"],
        "features": FEATURE_COLUMNS,
        "feature_labels": FEATURE_LABELS,
        "seasons": seasons,
        "decades": sorted({decade_label(s) for s in seasons}),
        "selected_model": {
            "algorithm": metrics["selected_model"]["algorithm"],
            "k": metrics["selected_model"]["k"],
            "silhouette": round(float(metrics["selected_model"]["silhouette"]), 4),
            "calinski_harabasz": round(float(metrics["selected_model"]["calinski_harabasz"]), 2),
            "davies_bouldin": round(float(metrics["selected_model"]["davies_bouldin"]), 4),
        },
        "evaluations": [
            {
                "algorithm": row["algorithm"],
                "k": row["k"],
                "silhouette": round(float(row["silhouette"]), 4),
                "calinski_harabasz": round(float(row["calinski_harabasz"]), 2),
                "davies_bouldin": round(float(row["davies_bouldin"]), 4),
                "min_cluster_size": row["min_cluster_size"],
            }
            for row in metrics["evaluations"]
        ],
        "pca": {
            "explained_variance_ratio": [
                round(float(x), 4) for x in metrics["pca"]["explained_variance_ratio"]
            ],
            "cumulative_2d": round(float(metrics["pca"]["cumulative_2d"]), 4),
            "cumulative_3d": round(float(metrics["pca"]["cumulative_3d"]), 4),
        },
        "archetypes": [
            {
                "cluster": int(cluster_id),
                "name": info["name"],
                "blurb": info["blurb"],
                "count": int(info["count"]),
                "exemplars": [
                    {
                        "player": ex["player"],
                        "season": ex.get("season"),
                        "team": ex.get("team"),
                        "pos": ex.get("pos"),
                    }
                    for ex in info["exemplars"][:5]
                ],
                "centroid_zscores": {
                    feat: round(float(info["centroid_zscores"][feat]), 3)
                    for feat in FEATURE_COLUMNS
                },
            }
            for cluster_id, info in sorted(archetypes.items())
        ],
        "players": players,
        "player_schema": [
            "id", "n", "s", "t", "p", "a", "gp", "mpg", "ppg", "rpg", "apg",
            "tr", "c", "pca0", "pca1", "features", "zscores",
        ],
    }


def write_explorer_files(payload: dict[str, Any], docs_dir: Path | None = None) -> None:
    docs = docs_dir or DOCS_DIR
    docs.mkdir(parents=True, exist_ok=True)
    json_path = docs / "explorer_data.json"
    bundle_path = docs / "explorer_bundle.js"
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # Keep the full player table in the JS bundle only so docs/ stays small enough
    # for GitHub Pages. The JSON file stores metadata, metrics, and archetypes.
    slim = {k: v for k, v in payload.items() if k != "players"}
    slim["player_count"] = len(payload["players"])
    slim["players_in"] = "explorer_bundle.js"
    json_path.write_text(json.dumps(slim, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    bundle_path.write_text("window.EXPLORER_DATA = " + serialized + ";\n", encoding="utf-8")
