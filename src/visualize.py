"""Dark-themed, high-DPI portfolio charts for the archetype explorer."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from src.config import FEATURE_COLUMNS, FEATURE_LABELS

BG = "#070b14"
PANEL = "#0e1628"
GRID = "#243049"
TEXT = "#e8eefc"
MUTED = "#93a4c3"
CYAN = "#3ee0ff"
MAGENTA = "#ff4fd8"
AMBER = "#ffc857"

ARCHETYPE_COLORS = [
    "#3ee0ff",
    "#ff4fd8",
    "#ffc857",
    "#7cffb2",
    "#9b8cff",
    "#ff7a59",
    "#5aa7ff",
    "#f472b6",
    "#34d399",
    "#fbbf24",
]


def _apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "savefig.facecolor": BG,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "axes.titlecolor": TEXT,
            "grid.color": GRID,
            "grid.alpha": 0.55,
            "font.size": 11,
            "font.weight": "regular",
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "legend.facecolor": PANEL,
            "legend.edgecolor": GRID,
            "legend.labelcolor": TEXT,
        }
    )


def _relative_luminance(color) -> float:
    r, g, b = to_rgb(color)
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    R, G, B = _lin(r), _lin(g), _lin(b)
    return 0.2126 * R + 0.7152 * G + 0.0722 * B


def _contrast_text(color) -> str:
    return "#071018" if _relative_luminance(color) > 0.45 else "#f4f7ff"


def plot_cluster_selection(evaluations: list[dict], path: Path) -> None:
    _apply_dark_style()
    eval_df = pd.DataFrame(evaluations)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=180)

    algo_style = {
        "kmeans": (CYAN, "K-Means"),
        "agglomerative": (MAGENTA, "Agglomerative (Ward)"),
        "gmm": (AMBER, "Gaussian Mixture"),
    }
    ax = axes[0]
    for algo, (color, label) in algo_style.items():
        subset = eval_df[eval_df["algorithm"] == algo].sort_values("k")
        ax.plot(
            subset["k"],
            subset["silhouette"],
            marker="o",
            linewidth=2.2,
            color=color,
            label=label,
        )
    ax.set_title("Silhouette score by K")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Silhouette score")
    ax.set_xticks(sorted(eval_df["k"].unique()))
    ax.grid(True, linestyle="--", linewidth=0.6)
    ax.legend(frameon=True)

    ax = axes[1]
    kmeans = eval_df[eval_df["algorithm"] == "kmeans"].sort_values("k")
    ax.plot(
        kmeans["k"],
        kmeans["inertia"],
        marker="o",
        linewidth=2.4,
        color=CYAN,
        label="K-Means inertia",
    )
    ax.set_title("K-Means elbow curve")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Inertia (within-cluster SSE)")
    ax.set_xticks(sorted(kmeans["k"].unique()))
    ax.grid(True, linestyle="--", linewidth=0.6)
    ax.legend(frameon=True)

    fig.suptitle(
        "NBA Player Archetypes · Era-Adjusted Cluster Selection (K = 4–10)",
        fontsize=16,
        color=TEXT,
        y=1.02,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pca_archetypes(
    frame: pd.DataFrame,
    coords: np.ndarray,
    labels: np.ndarray,
    archetype_names: dict[int, str],
    exemplars: dict[int, list[dict]],
    explained: list[float],
    path: Path,
) -> None:
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(12.4, 8.6), dpi=180)
    for cluster_id in sorted(set(labels)):
        mask = labels == cluster_id
        color = ARCHETYPE_COLORS[cluster_id % len(ARCHETYPE_COLORS)]
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=38,
            c=color,
            alpha=0.82,
            edgecolors="#071018",
            linewidths=0.35,
            label=f"{archetype_names[cluster_id]} ({int(mask.sum())})",
        )

    labeled: set[str] = set()
    offsets = [(8, 8), (8, -12), (-70, 8), (-70, -12), (10, 16), (-78, 16)]
    label_i = 0
    for cluster_id, players in exemplars.items():
        for exemplar in players[:1]:
            name = exemplar["player"]
            if name in labeled:
                continue
            idx = frame.index[frame["PLAYER_NAME"] == name]
            if len(idx) == 0:
                continue
            i = int(idx[0])
            dx, dy = offsets[label_i % len(offsets)]
            ax.annotate(
                name,
                (coords[i, 0], coords[i, 1]),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8,
                color=TEXT,
                arrowprops={"arrowstyle": "-", "color": GRID, "lw": 0.6},
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "#0b1220",
                    "edgecolor": GRID,
                    "alpha": 0.9,
                },
            )
            labeled.add(name)
            label_i += 1

    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)")
    ax.set_title("PCA map of 2025-26 rotation players (era-adjusted archetypes)")
    ax.grid(True, linestyle="--", linewidth=0.55)
    legend = ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=True,
        fontsize=9,
        title="Archetype",
    )
    legend.get_title().set_color(TEXT)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_archetype_heatmap(
    centroids: pd.DataFrame,
    archetype_names: dict[int, str],
    path: Path,
) -> None:
    _apply_dark_style()
    ordered = centroids.copy()
    ordered.index = [archetype_names[int(i)] for i in ordered.index]
    data = ordered[FEATURE_COLUMNS]
    cmap = LinearSegmentedColormap.from_list(
        "cyber_div",
        ["#1d4ed8", "#0e1628", "#f97316"],
    )
    fig, ax = plt.subplots(figsize=(13.6, 6.8), dpi=180)
    vmax = float(np.nanmax(np.abs(data.to_numpy())))
    vmax = max(vmax, 0.8)
    im = ax.imshow(data.to_numpy(), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(FEATURE_COLUMNS)))
    ax.set_xticklabels([FEATURE_LABELS[c] for c in FEATURE_COLUMNS], rotation=40, ha="right")
    ax.set_yticks(range(len(data.index)))
    ax.set_yticklabels(list(data.index))
    ax.set_title("Archetype era-adjusted z-score profiles (1979-80 to 2025-26)")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = float(data.iloc[i, j])
            cell_color = im.cmap(im.norm(value))
            ax.text(
                j,
                i,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=_contrast_text(cell_color),
                fontweight="regular",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color=MUTED)
    cbar.outline.set_edgecolor(GRID)
    plt.setp(cbar.ax.get_yticklabels(), color=MUTED)
    cbar.set_label("Mean era-adjusted z-score", color=TEXT)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_position_vs_archetype(
    frame: pd.DataFrame,
    labels: np.ndarray,
    archetype_names: dict[int, str],
    path: Path,
) -> None:
    _apply_dark_style()
    positions = ["PG", "SG", "SF", "PF", "C"]
    pos_colors = {
        "PG": "#3ee0ff",
        "SG": "#9b8cff",
        "SF": "#7cffb2",
        "PF": "#ffc857",
        "C": "#ff7a59",
    }
    table = pd.crosstab(
        pd.Series(labels, name="cluster"),
        frame["POS"].fillna("UNK"),
    )
    for pos in positions:
        if pos not in table.columns:
            table[pos] = 0
    table = table[positions]
    table.index = [archetype_names[int(i)] for i in table.index]

    fig, ax = plt.subplots(figsize=(12.6, 6.6), dpi=180)
    bottoms = np.zeros(len(table))
    x = np.arange(len(table))
    for pos in positions:
        values = table[pos].to_numpy(dtype=float)
        bars = ax.bar(
            x,
            values,
            bottom=bottoms,
            color=pos_colors[pos],
            width=0.72,
            label=pos,
            edgecolor="#071018",
            linewidth=0.4,
        )
        for bar, value, bottom in zip(bars, values, bottoms):
            if value >= 6:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom + value / 2,
                    str(int(value)),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=_contrast_text(pos_colors[pos]),
                    fontweight="bold",
                )
        bottoms += values

    ax.set_xticks(x)
    ax.set_xticklabels(list(table.index), rotation=18, ha="right")
    ax.set_ylabel("Qualifying player-seasons")
    ax.set_title("Traditional positions vs. ML archetypes, 1979-80 to 2025-26")
    ax.legend(title="Listed position", ncol=5, loc="upper right", frameon=True)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.55)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def copy_figures(src_dir: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for png in src_dir.glob("*.png"):
        target = dest_dir / png.name
        target.write_bytes(png.read_bytes())
