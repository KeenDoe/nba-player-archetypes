# NBA Player Archetype Explorer

Unsupervised clustering of **real 2025-26 NBA regular-season rotation players** into data-driven archetypes. The model uses *style and role* features (per-36 rates, shooting mix, playmaking, rebounding, defensive activity), then serves the results as a zero-backend interactive explorer.

This is a portfolio unsupervised-learning project: public data in, documented filters, model comparison, interpretable clusters, and a static GitHub Pages app.

## What the model found

**Season:** 2025-26 regular season (most recent completed NBA season as of this build)  
**Source:** [Basketball-Reference 2025-26 totals](https://www.basketball-reference.com/leagues/NBA_2026_totals.html)  
**Why this source:** `stats.nba.com` / `nba_api` timed out or returned 403 from the build environment. Basketball-Reference provided the complete season table, traditional positions, and combined `2TM` / `3TM` / `4TM` lines for traded players.

| Stage | Count |
| --- | ---: |
| Raw player rows downloaded (includes team splits) | 733 |
| Unique players after keeping one combined season line | 582 |
| Qualifying rotation players | 339 |
| Qualifying players who were traded | 45 |

**Filter (documented cutoff):** `GP >= 25` **and** `MPG >= 15.0`.  
Traded players keep their combined season line so each player appears once. The display team is the slash-separated list of clubs (for example `LAC/CLE` for James Harden).

### Selected model

K-Means, **K = 7**, `n_init=25`, `random_state=42`, features standardized with `StandardScaler`.

| Algorithm | K | Silhouette | Calinski-Harabasz | Davies-Bouldin |
| --- | ---: | ---: | ---: | ---: |
| **K-Means (selected)** | **7** | **0.1393** | **55.33** | **1.7093** |
| Agglomerative (Ward) | 7 | 0.0995 | 48.33 | 1.8650 |
| Gaussian Mixture | 7 | 0.1066 | 47.12 | 2.1327 |
| K-Means (best silhouette overall) | 4 | 0.1561 | 74.22 | 1.8294 |

K = 4 scores a higher silhouette, which is common when the first split is just “guards vs. bigs.” K = 7 was selected because it sits in the interpretable 6–8 band, posts the best K-Means Davies-Bouldin among K = 4–9, keeps every cluster at 23+ players, and recovers distinct basketball roles.

Silhouette values around 0.14 are expected: NBA roles overlap, and the embedding is continuous rather than a set of tight islands.

### Discovered archetypes

Names were assigned from each cluster’s **z-score centroid**, then checked against exemplar players. They were not painted onto positions in advance.

| Archetype | Players | Centroid signature | Exemplars |
| --- | ---: | --- | --- |
| Floor Spacers | 71 | 3P rate **+1.03**, FTA **−0.83**, creation below average | Toumani Camara, Donte DiVincenzo, Julian Champagnie |
| Secondary Playmakers | 56 | AST/36 **+1.20**, AST/TOV **+0.83**, scoring near average | VJ Edgecombe, Ryan Rollins, Brandin Podziemski |
| Defensive Specialists | 56 | STL/36 **+1.03**, PTS/36 **−0.95**, FGA/36 **−0.89** | Kris Dunn, Jake LaRavia, Bruce Brown |
| Two-Way Frontcourt | 53 | DREB/36 **+0.97**, BLK/36 **+0.66**, scoring near average | Jabari Smith Jr., Jaden McDaniels, Onyeka Okongwu |
| High-Volume Scorers | 47 | PTS/36 **+1.29**, FGA/36 **+1.37**, 3PA/36 **+0.88** | Kevin Durant, Tyrese Maxey, Desmond Bane |
| Rim-Protecting Bigs | 33 | OREB/36 **+2.29**, BLK/36 **+1.56**, 3P rate **−1.81** | Rudy Gobert, Deandre Ayton, Neemias Queta |
| Primary Shot Creators | 23 | PTS/36 **+1.76**, FTA/36 **+2.30**, AST/36 **+1.50** | Julius Randle, Jalen Johnson, Paolo Banchero |

Primary Shot Creators also contains Luka Dončić, Shai Gilgeous-Alexander, Nikola Jokić, Giannis Antetokounmpo, and Victor Wembanyama. Those stars sit farther from the centroid than the listed exemplars because their per-36 creation load is extreme; nearest-neighbor search still finds the right peers (Jokić → Jalen Johnson, Cade Cunningham, Giannis; Wembanyama → Chet Holmgren, Alex Sarr, Joel Embiid).

### PCA

PCA is fit on the same standardized 15-feature matrix.

| Component | Explained variance |
| --- | ---: |
| PC1 | 28.6% |
| PC2 | 25.8% |
| PC1 + PC2 | **54.4%** |
| PC1 + PC2 + PC3 | 65.9% |

PC1 is a **perimeter vs. interior** axis: positive loadings on 3P rate and 3PA/36, negative loadings on OREB, DREB, and BLK.  
PC2 is a **creation / usage** axis: PTS, FGA, FTA, AST, and TOV all load positively.

## Feature set

All clustering features are rates, not season totals:

- Scoring / shooting: `PTS_per36`, `FGA_per36`, `FG3A_per36`, `three_point_rate` (`FG3A / FGA`), `FTA_per36`, `FT_rate` (`FTA / FGA`), `TS_pct`
- Playmaking: `AST_per36`, `TOV_per36`, `AST_to_TOV`
- Rebounding / defense: `OREB_per36`, `DREB_per36`, `STL_per36`, `BLK_per36`, `PF_per36`

True shooting uses the standard formula `PTS / (2 * (FGA + 0.44 * FTA))`. Standardization lives inside a scikit-learn `Pipeline`.

## Charts

| Cluster selection | PCA archetypes |
| --- | --- |
| ![Cluster selection](docs/figures/cluster_selection.png) | ![PCA archetypes](docs/figures/pca_archetypes.png) |

| Archetype heatmap | Position vs. archetype |
| --- | --- |
| ![Archetype heatmap](docs/figures/archetype_heatmap.png) | ![Position vs archetype](docs/figures/position_vs_archetype.png) |

The same PNGs are written to `reports/figures/` and copied to `docs/figures/`.

## Interactive explorer

Open `docs/index.html` in a browser, or serve the folder:

```bash
python -m http.server 8000 --directory docs
```

Then visit `http://127.0.0.1:8000`. The app is static: `docs/explorer_bundle.js` loads the player table, PCA coordinates, centroids, metrics, and top-5 neighbors with no backend.

Try searching **Nikola Jokic**, **Stephen Curry**, **Tyrese Maxey**, or **Victor Wembanyama**. Neighbor chips are clickable.

## How to run (Windows-friendly)

From the repository root, in PowerShell or Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m src.train
python -m pytest
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.train
python -m pytest
```

`python -m src.train` downloads the season table on first run and caches it under `data/` (gitignored). Later runs reuse the cache. Force a refresh with:

```bash
python -c "from src.train import run; run(force_fetch=True)"
```

## Project layout

```
data/                  raw cache (.gitkeep only in git)
src/fetch_data.py      download, cache, traded-player collapse, filters
src/features.py        per-36 / rate features + StandardScaler pipeline
src/cluster.py         K-Means, Ward, GMM evaluation and archetype naming
src/similarity.py      Euclidean / cosine nearest neighbors
src/visualize.py       dark-theme portfolio charts
src/export_docs.py     static JSON/JS for the explorer
src/train.py           end-to-end pipeline
reports/metrics.json   exact metrics, centroids, PCA loadings, assignments
docs/                  GitHub Pages explorer
tests/                 pytest coverage for cleaning, features, clustering, export
```

## ML takeaways

1. **Style beats volume.** Per-36 and rate features keep high-minute stars from clustering only because they play more.
2. **Internal scores and basketball sense disagree on K.** K = 4 wins silhouette by recovering the guard/big split. K = 7 is the better *interpretable* model.
3. **K-Means beat Ward and GMM** on this standardized rate matrix at the selected K.
4. **Positions leak into clusters, they do not define them.** Rim-Protecting Bigs are almost all centers; Floor Spacers mix SG/SF/PF; Primary Shot Creators mix Luka, Jokić, and Wembanyama.
5. **Nearest neighbors and cluster labels answer different questions.** Wembanyama’s cluster is high-usage creation; his nearest neighbors are other long, high-block forwards and bigs.
6. **Unsupervised labels need centroid inspection.** A cluster of Jabari Smith Jr. and Jaden McDaniels is a two-way frontcourt group, even though a generic “bigs” label would also fit the rebounding rates.

## Tests

`python -m pytest` checks:

- traded-player deduplication and the GP/MPG filter
- per-36 / TS% formulas and absence of NaN/inf
- clustering reproducibility and metric bounds
- similarity symmetry and self-exclusion
- `docs/` payload integrity and chart files

## Data notes

- Regular-season totals only; playoffs are excluded.
- Basketball-Reference player IDs come from player-page slugs (`jokicni01`).
- Raw HTML/CSV stays in `data/` and is not committed.
- `reports/qualifying_players.csv` is the processed modeling table used by tests and review.
