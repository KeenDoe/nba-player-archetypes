"""Exported docs payloads and figures must stay complete and consistent."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"


def test_metrics_json_contains_required_sections():
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    for key in ("dataset", "features", "evaluations", "selected_model", "archetypes", "pca"):
        assert key in metrics
    assert metrics["dataset"]["season_start"] == "1979-80"
    assert metrics["dataset"]["season_end"] == "2025-26"
    assert metrics["dataset"]["n_seasons"] == 47
    assert metrics["dataset"]["qualifying_player_seasons"] >= 10000
    assert len(metrics["evaluations"]) == 21
    assert "loadings" in metrics["pca"]
    assert "example_twins" in metrics


def _bundle_payload():
    bundle = (DOCS / "explorer_bundle.js").read_text(encoding="utf-8")
    assert bundle.startswith("window.EXPLORER_DATA = ")
    raw = bundle[len("window.EXPLORER_DATA = ") :].rstrip().rstrip(";")
    return json.loads(raw)


def test_explorer_json_and_bundle_agree():
    meta = json.loads((DOCS / "explorer_data.json").read_text(encoding="utf-8"))
    payload = _bundle_payload()
    assert meta["player_count"] == len(payload["players"])
    assert payload["meta"]["qualifying_player_seasons"] == len(payload["players"])
    keys = [(p[0], p[2]) for p in payload["players"]]
    assert len(keys) == len(set(keys))
    for player in payload["players"][:50]:
        assert len(player) == 45
        assert player[2]
    stars = {(p[1], p[2]) for p in payload["players"]}
    for item in (
        ("Nikola Jokić", "2025-26"),
        ("Stephen Curry", "2015-16"),
        ("Michael Jordan", "1995-96"),
        ("LeBron James", "2012-13"),
    ):
        assert item in stars


def test_docs_app_and_figures_exist():
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    twins = (DOCS / "twins.html").read_text(encoding="utf-8")
    assert "explorer_bundle.js" in html
    assert "data:image/svg+xml" in html
    assert "Statistical Twins" in html
    assert 'href="./twins.html"' in html
    assert 'href="./index.html"' in html
    assert "explorer_bundle.js" in twins
    assert "explorer_data.json" not in twins
    assert "Top 10 Statistical Twins" in twins
    assert "Exclude same player's other seasons" in twins
    assert "Era-Adjusted (Within-Season Z-Scores)" in twins
    assert "Raw Per-36 / Efficiency" in twins
    assert "window.EXPLORER_DATA =" not in twins
    assert "src=\"explorer_bundle.js\"" in twins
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


def test_docs_payload_stays_compact():
    total = sum(p.stat().st_size for p in DOCS.rglob("*") if p.is_file())
    assert total < 6_000_000
