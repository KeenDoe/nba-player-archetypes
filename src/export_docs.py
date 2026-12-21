"""Export static explorer payloads for the zero-backend GitHub Pages app."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DOCS_DIR, FEATURE_COLUMNS, FEATURE_LABELS


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if pd.isna(value):
        return None
    return value


def build_explorer_payload(
    frame: pd.DataFrame,
    scaled: np.ndarray,
    labels: np.ndarray,
    coords: np.ndarray,
    neighbors: dict[str, list[dict[str, Any]]],
    archetypes: dict[int, dict[str, Any]],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    players = []
    for i, row in frame.iterrows():
        name = str(row["PLAYER_NAME"])
        zscores = {feat: float(scaled[i, j]) for j, feat in enumerate(FEATURE_COLUMNS)}
        raw_features = {feat: float(row[feat]) for feat in FEATURE_COLUMNS}
        neighbor_rows = []
        for nb in neighbors[name]:
            neighbor_rows.append(
                {
                    "player": nb["player"],
                    "euclidean": round(float(nb["euclidean"]), 4),
                    "cosine": round(float(nb["cosine"]), 4),
                    "archetype": archetypes[int(labels[int(nb["index"])])]["name"],
                }
            )
        players.append(
            {
                "id": str(row.get("PLAYER_ID") or name),
                "name": name,
                "team": str(row["TEAM_ABBREVIATION"]),
                "pos": None if pd.isna(row.get("POS")) else str(row.get("POS")),
                "age": None if pd.isna(row.get("AGE")) else int(row["AGE"]),
                "gp": int(row["GP"]),
                "min": float(row["MIN"]),
                "mpg": round(float(row["MPG"]), 2),
                "ppg": round(float(row["PPG"]), 2),
                "rpg": round(float(row["RPG"]), 2),
                "apg": round(float(row["APG"]), 2),
                "traded": bool(row.get("TRADED", False)),
                "cluster": int(labels[i]),
                "archetype": archetypes[int(labels[i])]["name"],
                "pca": [round(float(coords[i, 0]), 4), round(float(coords[i, 1]), 4), round(float(coords[i, 2]), 4)],
                "zscores": {k: round(v, 4) for k, v in zscores.items()},
                "features": {k: round(v, 4) for k, v in raw_features.items()},
                "neighbors": neighbor_rows,
            }
        )

    payload = {
        "meta": metrics["dataset"],
        "features": FEATURE_COLUMNS,
        "feature_labels": FEATURE_LABELS,
        "selected_model": metrics["selected_model"],
        "evaluations": metrics["evaluations"],
        "pca": metrics["pca"],
        "archetypes": [
            {
                "cluster": int(cluster_id),
                "name": info["name"],
                "blurb": info["blurb"],
                "count": int(info["count"]),
                "exemplars": info["exemplars"],
                "centroid_zscores": info["centroid_zscores"],
            }
            for cluster_id, info in sorted(archetypes.items())
        ],
        "players": players,
    }
    return _json_safe(payload)


def write_explorer_files(payload: dict[str, Any], docs_dir: Path | None = None) -> None:
    docs = docs_dir or DOCS_DIR
    docs.mkdir(parents=True, exist_ok=True)
    json_path = docs / "explorer_data.json"
    bundle_path = docs / "explorer_bundle.js"
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    json_path.write_text(serialized, encoding="utf-8")
    bundle_path.write_text(
        "window.EXPLORER_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
