# NBA Player Archetype Explorer

Unsupervised clustering of **real NBA regular-season rotation player-seasons** from **1979-80 through 2025-26**, plus a Statistical Twins lookup in era-adjusted feature space. The model uses *style and role* features (per-36 rates, shooting mix, playmaking, rebounding, defensive activity), then serves the results as a zero-backend interactive explorer.

This is a portfolio unsupervised-learning project: public data in, documented filters, model comparison, interpretable clusters, cross-era similarity search, and a static GitHub Pages app.

## What the model found

**Seasons:** 1979-80 through 2025-26 (**47** regular seasons)  
**Source:** Basketball-Reference season totals, for example [2025-26](https://www.basketball-reference.com/leagues/NBA_2026_totals.html) and [1979-80](https://www.basketball-reference.com/leagues/NBA_1980_totals.html)  
**Why this source:** `stats.nba.com` / `nba_api` timed out or returned 403 from the build environment. Basketball-Reference provided complete season tables, traditional positions, player IDs, and combined `2TM` / `3TM` / `4TM` / `TOT` lines for traded players.

**Why 1979-80 is the natural start:** it is the first NBA season with the three-point line. Basketball-Reference season totals from 1979-80 onward include `3PA`, `STL`, `BLK`, and `TOV` with no missing values on the cached 1979-80 table (357 raw rows, 0 nulls in those columns). Earlier seasons lack a comparable three-point and stocks/turnover feature set, so they are excluded.

| Stage | Count |
| --- | ---: |
| Seasons downloaded | 47 |
| Raw player rows (includes team splits) | 25,349 |
| Unique player-seasons after keeping one combined line | 20,550 |
| Unique players | 3,819 |
| Qualifying rotation player-seasons | 12,620 |
| Qualifying traded player-seasons | 1,249 |

**Filter (documented cutoff):** `GP >= 25` **and** `MPG >= 15.0`.  
Traded players keep their combined season line so each `(player, season)` appears once. The display team is the slash-separated list of clubs (for example `LAC/CLE` for James Harden in 2025-26). Same display names in the same season stay distinct when Basketball-Reference player IDs differ (two Charles Jones seasons in 1984-85, for example).

### Era adjustment

Raw 3PA and pace changed sharply from 1980 to 2026. Distance on raw rates would mostly match 1980s guards to other 1980s guards. Clustering and Statistical Twins therefore use **within-season z-scores**: each qualifying player-season is standardized against that season's qualifying-player mean and population standard deviation (`ddof=0`). Raw per-36 and efficiency stats are kept for display.

### Selected model

K-Means, **K = 6**, `n_init=15`, `random_state=42`, fit on the 15 era-adjusted features.

| Algorithm | K | Silhouette | Calinski-Harabasz | Davies-Bouldin |
| --- | ---: | ---: | ---: | ---: |
| **K-Means (selected)** | **6** | **0.1352** | **2224.23** | **1.7590** |
| Agglomerative (Ward) | 6 | 0.0886 | 1833.51 | 2.0119 |
| Gaussian Mixture | 6 | 0.0378 | 1368.26 | 3.3376 |
| K-Means (best silhouette overall) | 4 | 0.1663 | 2776.66 | 1.7173 |

K = 4 scores a higher silhouette, which is common when the first split is close to “perimeter vs. interior.” K = 6 was selected because it sits in the interpretable 6–8 band, beats Ward and GMM at the same K, keeps every cluster at 1,657+ player-seasons, and recovers distinct basketball roles.

Silhouette values around 0.14 are expected: NBA roles overlap, and the embedding is continuous rather than a set of tight islands.

### Discovered archetypes

Names were assigned from each cluster’s **era-adjusted centroid**, then checked against exemplar player-seasons. They were not painted onto positions in advance.

| Archetype | Player-seasons | Centroid signature | Exemplars |
| --- | ---: | --- | --- |
| Low-Usage Role Players | 2,687 | PTS/36 **−0.49**, AST/36 **−0.50**, TS% **−0.48** | Tyrone Corbin 1990-91, Chris Mills 1996-97, Sam Mitchell 1990-91 |
| Floor Spacers | 2,406 | 3P rate **+1.31**, 3PA/36 **+1.14**, FTA/36 **−0.78** | Joe Johnson 2003-04, Cuttino Mobley 2003-04, Michael Finley 1995-96 |
| Primary Shot Creators | 2,012 | PTS/36 **+1.30**, FGA/36 **+1.27**, FTA/36 **+0.97** | Latrell Sprewell 1993-94, Michael Finley 1999-00, Michael Finley 2000-01 |
| Secondary Playmakers | 1,960 | AST/36 **+1.55**, AST/TOV **+1.39**, STL/36 **+0.88** | Baron Davis 2001-02, Mark Jackson 1987-88, Norm Nixon 1979-80 |
| Rim-Protecting Bigs | 1,898 | OREB/36 **+1.46**, BLK/36 **+1.31**, 3P rate **−1.05** | Buck Williams 1985-86, Robert Parish 1986-87, Charles Oakley 1993-94 |
| Scoring Bigs | 1,657 | FTA/36 **+1.18**, DREB/36 **+1.09**, PTS/36 **+0.90** | Vin Baker 1994-95, Karl Malone 1993-94, Juwan Howard 1996-97 |

Star assignments on this historical fit: **Nikola Jokić 2025-26** is a Scoring Big; **Stephen Curry 2015-16**, **LeBron James 2012-13**, and **Michael Jordan 1995-96** are Primary Shot Creators.

### PCA

PCA is fit on the same 15 era-adjusted features.

| Component | Explained variance |
| --- | ---: |
| PC1 | 33.8% |
| PC2 | 21.8% |
| PC1 + PC2 | **55.6%** |
| PC1 + PC2 + PC3 | 66.8% |

PC1 is a **perimeter vs. interior** axis: offensive rebounds, defensive rebounds, and blocks load positively; 3P rate, 3PA/36, and AST/TOV load negatively.  
PC2 is a **creation / usage** axis: PTS, FGA, FTA, and TOV all load positively.

## Statistical Twins

For any selected `(player, season)`, the explorer ranks other qualifying player-seasons in the 15-dimensional era-adjusted space.

1. Cosine similarity measures profile shape.
2. Standardized Euclidean distance measures how far apart the z-score vectors sit.
3. The displayed **similarity score** is  
   `0.7 * ((cosine + 1) / 2 * 100) + 0.3 * (100 / (1 + euclidean))`, rounded to 1 decimal.
4. Twins are sorted by that score, then cosine, then Euclidean distance.

Default lookup is **All-Time / Cross-Era** and **excludes the query player’s other seasons**. The UI can include those seasons, restrict twins to the **same season**, or restrict them to a **decade** (1979-80 is grouped with the 1980s). Each twin shows the similarity percentage, archetype badge, raw per-36 / efficiency comparison, and side-by-side era-adjusted z-score bars.

Example All-Time twins (own seasons excluded):

| Query | Closest Statistical Twins |
| --- | --- |
| Nikola Jokić 2025-26 | LeBron James 2016-17 (73.8%), LeBron James 2017-18 (73.3%), Domantas Sabonis 2020-21 (73.0%) |
| Stephen Curry 2015-16 | Michael Jordan 1989-90 (73.8%), Ray Allen 2000-01 (73.3%), Clyde Drexler 1991-92 (73.1%) |
| LeBron James 2012-13 | Michael Jordan 1988-89 (78.7%), Kawhi Leonard 2020-21 (76.6%), Shai Gilgeous-Alexander 2025-26 (75.1%) |
| Michael Jordan 1995-96 | Kobe Bryant 2008-09 (78.3%), Kawhi Leonard 2025-26 (78.0%), Kawhi Leonard 2019-20 (78.0%) |

These explorer scores use the same 2-decimal era-adjusted vectors stored in `docs/explorer_bundle.js`.

These matches are style twins, not career-value rankings. Era adjustment is what lets a 1995-96 season sit next to a 2025-26 season.

## Feature set

All clustering features are rates, not season totals:

- Scoring / shooting: `PTS_per36`, `FGA_per36`, `FG3A_per36`, `three_point_rate` (`FG3A / FGA`), `FTA_per36`, `FT_rate` (`FTA / FGA`), `TS_pct`
- Playmaking: `AST_per36`, `TOV_per36`, `AST_to_TOV`
- Rebounding / defense: `OREB_per36`, `DREB_per36`, `STL_per36`, `BLK_per36`, `PF_per36`

True shooting uses the standard formula `PTS / (2 * (FGA + 0.44 * FTA))`. Era adjustment is applied after these rates are computed.

## Charts

| Cluster selection | PCA archetypes |
| --- | --- |
| ![Cluster selection](docs/figures/cluster_selection.png) | ![PCA archetypes](docs/figures/pca_archetypes.png) |

| Archetype heatmap | Position vs. archetype |
| --- | --- |
| ![Archetype heatmap](docs/figures/archetype_heatmap.png) | ![Position vs archetype](docs/figures/position_vs_archetype.png) |

The same PNGs are written to `reports/figures/` and copied to `docs/figures/`. The PCA chart shows 2025-26 so labels stay readable; the archetype colors come from the all-era fit.

## Interactive explorer

Open `docs/index.html` in a browser, or serve the folder:

```bash
python -m http.server 8000 --directory docs
```

Then visit `http://127.0.0.1:8000`. The app is static. `docs/explorer_bundle.js` holds the compact player-season table; `docs/explorer_data.json` holds metadata and metrics. The full `docs/` folder is about 4.1 MB.

The PCA map shows the selected season (default **2025-26**) so the canvas stays fast. Search covers every qualifying player-season, including queries such as **Michael Jordan 1995-96** and **Nikola Jokic 2025-26**. Use the season selector to move from 1979-80 through 2025-26, filter by archetype, and open Statistical Twins from the player card.

A dedicated twins page lives at `docs/twins.html`. Search a player, pick one of that player's qualifying seasons, and rank the top 10 Statistical Twins. Both pages load the same `docs/explorer_bundle.js` payload. The twins page can switch between era-adjusted z-scores (default) and globally standardized raw per-36 / efficiency rates, and it opens a side-by-side panel with raw stats, z-score bars, and a radar overlay.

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

`python -m src.train` downloads each season table on first run and caches it under `data/seasons/` (gitignored). Later runs reuse the cache. Force a refresh with:

```bash
python -c "from src.train import run; run(force_fetch=True)"
```

A full refresh waits between Basketball-Reference requests. Cached training on this 47-season table takes a few minutes because K-Means, Ward, and GMM are scored for K = 4 through 10.

## Project layout

```
data/                  raw cache (.gitkeep only in git)
src/fetch_data.py      download, cache, traded-player collapse, filters
src/features.py        per-36 / rate features + within-season z-scores
src/cluster.py         K-Means, Ward, GMM evaluation and archetype naming
src/similarity.py      Statistical Twins in era-adjusted space
src/visualize.py       dark-theme portfolio charts
src/export_docs.py     compact static JSON/JS for the explorer
src/train.py           end-to-end pipeline
reports/metrics.json   exact metrics, centroids, PCA loadings, example twins
reports/qualifying_player_seasons.csv  processed modeling table
docs/                  GitHub Pages explorer (`index.html` and `twins.html`)
tests/                 pytest coverage for cleaning, features, twins, clustering, export
```

## ML takeaways

1. **Style beats volume.** Per-36 and rate features keep high-minute stars from clustering only because they play more.
2. **Era adjustment is required for cross-decade comparison.** Within-season z-scores put 1980s and 2020s seasons on the same scale before distance or clustering.
3. **Internal scores and basketball sense disagree on K.** K = 4 wins silhouette by recovering a coarse perimeter/interior split. K = 6 is the better *interpretable* model.
4. **K-Means beat Ward and GMM** on this era-adjusted matrix at the selected K.
5. **Positions leak into clusters, they do not define them.** Rim-Protecting Bigs are mostly centers; Floor Spacers mix SG/SF; Secondary Playmakers are mostly point guards.
6. **Statistical Twins and cluster labels answer different questions.** Jokić 2025-26 is a Scoring Big; his closest all-time twins include LeBron James creation seasons and Domantas Sabonis.
7. **Unsupervised labels need centroid inspection.** A low-usage cluster with near-average steal rate is a role-player group, even if a generic “defense” label would also be tempting.

## Tests

`python -m pytest` checks:

- traded-player deduplication, including multi-season `(player, season)` collapse
- the GP/MPG filter
- per-36 / TS% formulas and absence of NaN/inf
- within-season z-scores (each season’s z-score means are ~0)
- clustering reproducibility and metric bounds
- Statistical Twins self-exclusion, optional inclusion of a player’s other seasons, same-season and decade scopes, and similarity-score bounds
- `docs/` payload integrity, unique `(player id, season)` keys, chart files, the dedicated twins page, and a docs size under 6 MB

## Data notes

- Regular-season totals only; playoffs are excluded.
- Basketball-Reference player IDs come from player-page slugs (`jokicni01`).
- Raw HTML/CSV stays in `data/` and is not committed.
- `reports/qualifying_player_seasons.csv` is the processed modeling table used by tests and review.
- Combined traded lines use `TOT` / `2TM` / `3TM` / `4TM` (and `5TM` if present).
