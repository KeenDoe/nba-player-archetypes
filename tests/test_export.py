"""Exported docs payloads and figures must stay complete and consistent."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"


def test_metrics_json_contains_required_sections():
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    for key in (
        "dataset",
        "features",
        "evaluations",
        "selected_model",
        "archetypes",
        "pca",
        "player_assignments",
    ):
        assert key in metrics
    assert metrics["dataset"]["season"] == "2025-26"
    assert metrics["dataset"]["qualifying_players"] == len(metrics["player_assignments"])
    assert len(metrics["evaluations"]) == 21
    assert "loadings" in metrics["pca"]
    assert len(metrics["pca"]["explained_variance_ratio"]) == 3


def test_explorer_json_and_bundle_agree():
    payload = json.loads((DOCS / "explorer_data.json").read_text(encoding="utf-8"))
    bundle = (DOCS / "explorer_bundle.js").read_text(encoding="utf-8")
    assert bundle.startswith("window.EXPLORER_DATA = ")
    assert payload["meta"]["qualifying_players"] == len(payload["players"])
    names = [p["name"] for p in payload["players"]]
    assert len(names) == len(set(names))
    for player in payload["players"]:
        assert len(player["neighbors"]) == 5
        assert player["name"] not in {n["player"] for n in player["neighbors"]}
        assert len(player["pca"]) == 3
        assert player["archetype"]
        for neighbor in player["neighbors"]:
            assert neighbor["player"] in names


def test_docs_app_and_figures_exist():
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert "explorer_bundle.js" in html
    assert "data:image/svg+xml" in html
    for name in (
        "cluster_selection.png",
        "pca_archetypes.png",
        "archetype_heatmap.png",
        "position_vs_archetype.png",
    ):
        report_fig = REPORTS / "figures" / name
        docs_fig = DOCS / "figures" / name
        assert report_fig.exists() and report_fig.stat().st_size > 1000
        assert docs_fig.exists() and docs_fig.stat().st_size > 1000
        assert f"figures/{name}" in html


def test_player_assignments_cover_known_stars():
    payload = json.loads((DOCS / "explorer_data.json").read_text(encoding="utf-8"))
    names = {p["name"] for p in payload["players"]}
    for star in (
        "Nikola Jokić",
        "Stephen Curry",
        "Tyrese Maxey",
        "Victor Wembanyama",
        "Luka Dončić",
    ):
        assert star in names
