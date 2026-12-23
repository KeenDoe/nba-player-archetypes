# NBA Player Archetype Explorer

Unsupervised clustering of **real NBA regular-season rotation player-seasons** from **1979-80 through 2025-26**, plus a Statistical Twins lookup in era-adjusted feature space. The model uses *style and role* features (per-36 rates, shooting mix, playmaking, rebounding, defensive activity), then serves the results as a zero-backend interactive explorer.

This is a portfolio unsupervised-learning project: public data in, documented filters, model comparison, interpretable clusters, cross-era similarity search, and a static GitHub Pages app.

**Live demos:** [Archetype Explorer](https://keendoe.github.io/projects/nba-archetypes/) · [Statistical Twins Finder](https://keendoe.github.io/projects/nba-archetypes/twins.html) · [Portfolio](https://keendoe.github.io/)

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

### How eras are adjusted

The league's shooting mix changed sharply between 1979-80 and 2025-26. Among qualifying player-seasons, the average **3PA per 36 minutes** rose from **0.43** in 1979-80 to **0.99** in 1988-89, **3.00** in 2012-13, and **5.56** in 2025-26. The average share of shots taken from three (**3P rate**) rose from **3.1%** to **42.5%** over the same span. In 1979-80, 0.5% of qualifying player-seasons took more than 30% of their shots from three; in 2025-26, 77.0% did.

Because of that shift, a raw 3PA/36 of 3 is unremarkable for a 2010s wing but extreme for a 1980s guard. Distance on raw rates would mostly reward "played in the same era" instead of "played the same role."

**1979-80 is the starting point** because it is the first NBA season with the three-point line, and Basketball-Reference season totals from that season on include `3PA`, `STL`, `BLK`, and `TOV` with no missing values. Every season in the dataset therefore has the same 15 style features.

**The adjustment:** clustering and Statistical Twins use **within-season z-scores**. For each of the 15 features, a player-season is standardized against the qualifying players in **its own season**:

```
z = (value - mean of that season's qualifying players) / population std of that season's qualifying players   (ddof=0)
```

A z-score of +1.0 means "one standard deviation above the typical rotation player *that season*," whether the season is 1981-82 or 2024-25. Raw per-36 and efficiency stats are kept for display, so the comparison panel can show both views.

**Measured effect on Statistical Twins** (all 12,620 qualifying player-seasons, top 10 All-Time twins, own seasons excluded; raw mode uses the twins page's globally standardized raw rates):

| Query decade | Share of dataset | Top-10 twins from the same decade, raw rates | Top-10 twins from the same decade, era-adjusted |
| --- | ---: | ---: | ---: |
| 1980s (incl. 1979-80) | 18.2% | 46.8% | 32.0% |
| 1990s | 19.9% | 26.7% | 23.6% |
| 2000s | 22.0% | 31.0% | 27.4% |
| 2010s | 24.3% | 34.0% | 29.4% |
| 2020s | 15.6% | 44.3% | 24.5% |
| **All queries** | | **35.8%** | **27.5%** |

Era adjustment cuts the extra pull toward a player's own decade: across all queries the same-decade share falls from 35.8% to 27.5%, and for 2020s queries from 44.3% to 24.5%. For example, **Stephen Curry 2015-16** has 7 of his top 10 raw-rate twins from the 2020s, but his top 10 era-adjusted twins are 1989-90 Michael Jordan, Ray Allen, Clyde Drexler, Manu Ginóbili, and 1986-87 Larry Bird.

### Selected model

K-Means, **K = 6**, `n_init=15`, `random_state=42`, fit on the 15 era-adjusted features.

| Algorithm | K | Silhouette | Calinski-Harabasz | Davies-Bouldin |
| --- | ---: | ---: | ---: | ---: |
| **K-Means (selected)** | **6** | **0.1352** | **2224.23** | **1.7590** |
| Agglomerative (Ward) | 6 | 0.0886 | 1833.51 | 2.0119 |
| Gaussian Mixture | 6 | 0.0378 | 1368.26 | 3.3376 |
| K-Means (best silhouette overall) | 4 | 0.1663 | 2776.66 | 1.7173 |

#### K sweep (K = 4 to 10)

| K | K-Means silhouette | Ward silhouette | GMM silhouette | K-Means Calinski-Harabasz | K-Means Davies-Bouldin | K-Means smallest cluster |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.1663 | 0.1237 | 0.0894 | 2776.66 | 1.7173 | 2,497 |
| 5 | 0.1423 | 0.1090 | 0.0565 | 2437.06 | 1.8254 | 2,223 |
| **6** | **0.1352** | **0.0886** | **0.0378** | **2224.23** | **1.7590** | **1,657** |
| 7 | 0.1256 | 0.0774 | 0.0352 | 2022.69 | 1.7920 | 1,104 |
| 8 | 0.1185 | 0.0678 | 0.0236 | 1850.36 | 1.8364 | 927 |
| 9 | 0.1153 | 0.0613 | 0.0170 | 1718.76 | 1.8436 | 631 |
| 10 | 0.1116 | 0.0558 | 0.0136 | 1610.64 | 1.8940 | 622 |

At every K from 4 to 10, K-Means has the highest silhouette of the three algorithms. Full values are in `reports/metrics.json`.

#### Why six clusters (K = 6)

K = 4 has the best raw internal scores (silhouette **0.1663**, Calinski-Harabasz **2776.66**, Davies-Bouldin **1.7173**), but it only finds four broad groups. Refitting K-Means with K = 4 on the same era-adjusted matrix and cross-tabulating against the K = 6 labels shows what those groups are:

| K = 4 group | Player-seasons | What it contains (share of the K = 6 archetypes) |
| --- | ---: | --- |
| Interior bigs | 3,588 | 52.9% Rim-Protecting Bigs, 25.4% Low-Usage Role Players, 21.7% Scoring Bigs |
| Perimeter role players | 3,992 | 55.8% Floor Spacers, 38.5% Low-Usage Role Players |
| High-usage scorers | 2,497 | 59.0% Primary Shot Creators, 35.0% Scoring Bigs |
| Playmakers | 2,543 | 76.0% Secondary Playmakers (77% point guards) |

At K = 4, Scoring Bigs are split between the interior and high-usage groups, and Low-Usage Role Players are split between the interior and perimeter groups. The six-role structure is lost.

K = 6 was selected because:

1. **It separates six distinct basketball roles** (see the archetype table below), where K = 4 merges them.
2. **It beats Ward and GMM at the same K on every metric:** silhouette 0.1352 vs. 0.0886 and 0.0378; Calinski-Harabasz 2224.23 vs. 1833.51 and 1368.26; Davies-Bouldin 1.7590 vs. 2.0119 and 3.3376 (lower is better).
3. **Every cluster stays large:** the smallest K = 6 cluster has **1,657** player-seasons, while K = 7 drops to 1,104 and K = 8 to 927.
4. **It sits in the interpretable 6–8 band** used by the selection rule, and from K = 6 onward silhouette keeps falling (0.1256 at K = 7, 0.1185 at K = 8) without adding a clearly new role.

Silhouette values around 0.14 are expected: NBA roles overlap, and the embedding is continuous rather than a set of tight islands. The "Where the groups overlap" section below measures it.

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

### Where the groups overlap

The six archetypes are useful labels, not hard borders. Three measurements on the 12,620 qualifying player-seasons show where they blend (distances are Euclidean in the 15-dimensional era-adjusted space, using each cluster's mean as its centroid):

- **5.3%** of player-seasons have a **negative silhouette**, meaning they sit closer on average to another cluster than to their own.
- **20.6%** have a silhouette below 0.05, and **17.3%** are within 0.25 distance units of the boundary between their cluster and the next-nearest one.

| Archetype | Mean silhouette | Share with silhouette < 0 | Share with silhouette < 0.05 |
| --- | ---: | ---: | ---: |
| Floor Spacers | 0.1659 | 0.0% | 10.6% |
| Primary Shot Creators | 0.1417 | 4.5% | 21.9% |
| Secondary Playmakers | 0.1325 | 7.5% | 24.9% |
| Low-Usage Role Players | 0.1315 | 1.9% | 15.6% |
| Scoring Bigs | 0.1243 | 6.6% | 24.1% |
| Rim-Protecting Bigs | 0.1067 | 14.4% | 31.3% |

**Closest centroid pairs** (smaller = more overlap):

| Archetype pair | Centroid distance | Player-seasons within 0.25 of the boundary |
| --- | ---: | ---: |
| Floor Spacers ↔ Low-Usage Role Players | 2.799 | 424 |
| Rim-Protecting Bigs ↔ Scoring Bigs | 3.156 | 235 |
| Floor Spacers ↔ Secondary Playmakers | 3.181 | 242 |
| Low-Usage Role Players ↔ Rim-Protecting Bigs | 3.211 | 298 |
| Primary Shot Creators ↔ Secondary Playmakers | 3.400 | 246 |

The farthest pairs are Secondary Playmakers ↔ Rim-Protecting Bigs (5.906) and Floor Spacers ↔ Rim-Protecting Bigs (5.569), so guards and interior bigs separate cleanly.

**What the overlap looks like:**

- **Floor Spacers ↔ Low-Usage Role Players** is the closest pair. Both are lower-usage perimeter players; the difference is mostly how three-point heavy the shot diet is. Boundary seasons include Brandon Miller 2023-24, Kent Bazemore 2015-16, Tayshaun Prince 2007-08, and Royce O'Neale 2020-21.
- **Low-Usage Role Players ↔ Rim-Protecting Bigs** is where most negative silhouettes land: 214 of the 274 Rim-Protecting Bigs with a negative silhouette are closer to Low-Usage Role Players. These are low-usage interior bigs such as Larry Nance 1982-83, Bill Laimbeer 1985-86, and Luc Mbah a Moute 2008-09.
- **Primary Shot Creators ↔ Secondary Playmakers** blends scoring guards with pass-first guards. Mo Williams 2009-10, Tim Hardaway 1992-93, Magic Johnson 1987-88, and Larry Bird 1990-91 all sit on this boundary.
- **Floor Spacers ↔ Secondary Playmakers** holds combo and catch-and-shoot guards such as Steve Blake 2008-09 and Jeff Hornacek 1995-96.
- **Rim-Protecting Bigs ↔ Scoring Bigs** separates defensive interior bigs from interior scorers. Charles Oakley 1989-90, Robert Parish 1986-87, Tyrone Hill 1994-95, and Lamar Odom 2008-09 sit between them.

Star seasons can also sit near a border: **Nikola Jokić 2025-26** is labeled a Scoring Big, but his silhouette is only **0.027** and his next-nearest centroid is Primary Shot Creators, which fits his twins list (LeBron James creation seasons).

## Statistical Twins

For any selected `(player, season)`, the explorer ranks other qualifying player-seasons in the 15-dimensional era-adjusted space.

1. Cosine similarity measures profile shape.
2. Standardized Euclidean distance measures how far apart the z-score vectors sit.
3. The displayed **similarity score** is  
   `0.7 * ((cosine + 1) / 2 * 100) + 0.3 * (100 / (1 + euclidean))`, rounded to 1 decimal.
4. Twins are sorted by that score, then cosine, then Euclidean distance.

Default lookup is **All-Time / Cross-Era** and **excludes the query player’s other seasons**. The UI can include those seasons, restrict twins to the **same season**, or restrict them to a **decade** (1979-80 is grouped with the 1980s). Each twin shows the similarity percentage, archetype badge, raw per-36 / efficiency comparison, and side-by-side era-adjusted z-score bars.

### Sample comparison: LeBron James 2012-13 vs. Michael Jordan 1988-89

Searching **LeBron James 2012-13** on the [Statistical Twins Finder](https://keendoe.github.io/projects/nba-archetypes/twins.html) (All-Time, era-adjusted, own seasons excluded) returns **Michael Jordan 1988-89** as the top twin at **78.7%** similarity (cosine 0.9491, Euclidean distance 1.8539). Both seasons are labeled **Primary Shot Creators**. Values below are copied from `docs/explorer_bundle.js`, the same data the page displays.

| | LeBron James 2012-13 (MIA) | Michael Jordan 1988-89 (CHI) |
| --- | --- | --- |
| Position / games / MPG | PF · 76 GP · 37.9 MPG | SG · 81 GP · 40.2 MPG |
| Per-game line | 26.8 PPG · 8.0 RPG · 7.2 APG | 32.5 PPG · 8.0 RPG · 8.0 APG |
| Archetype | Primary Shot Creators | Primary Shot Creators |

| Feature | LeBron raw | Jordan raw | LeBron z | Jordan z | z gap (LeBron − Jordan) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PTS / 36 | 25.48 | 29.12 | +2.85 | +2.92 | −0.07 |
| FGA / 36 | 16.94 | 19.85 | +1.64 | +1.91 | −0.27 |
| 3PA / 36 | 3.18 | 1.08 | +0.07 | +0.07 | +0.00 |
| 3P rate | 0.19 | 0.05 | −0.30 | −0.20 | −0.10 |
| FTA / 36 | 6.69 | 8.77 | +2.20 | +2.68 | −0.48 |
| FT rate | 0.40 | 0.44 | +1.09 | +0.99 | +0.10 |
| TS% | 0.640 | 0.610 | +2.39 | +1.92 | +0.47 |
| AST / 36 | 6.89 | 7.19 | +1.73 | +1.33 | +0.40 |
| TOV / 36 | 2.83 | 3.21 | +1.18 | +1.07 | +0.11 |
| AST/TOV | 2.44 | 2.24 | +1.19 | +0.75 | +0.44 |
| OREB / 36 | 1.21 | 1.65 | −0.36 | −0.42 | +0.06 |
| DREB / 36 | 6.42 | 5.56 | +0.99 | +0.71 | +0.28 |
| STL / 36 | 1.61 | 2.59 | +1.06 | +2.21 | **−1.15** |
| BLK / 36 | 0.84 | 0.72 | +0.11 | −0.08 | +0.19 |
| PF / 36 | 1.38 | 2.73 | −1.78 | −0.74 | **−1.04** |

**Why they match:** both were high-usage, high-efficiency creators. Each scored about 2.9 standard deviations above his season's typical rotation player (PTS/36 z +2.85 vs. +2.92), drew fouls at a high rate (FTA/36 z +2.20 vs. +2.68), finished efficiently (TS% z +2.39 vs. +1.92), and created for teammates (AST/36 z +1.73 vs. +1.33). Era adjustment is visible in 3PA/36: LeBron attempted almost three times as many threes per 36 minutes (3.18 vs. 1.08), yet both sit at exactly +0.07 relative to their own seasons.

**Where the similarities end:** the two biggest gaps are defensive activity and fouls. Jordan was an elite ball hawk in 1988-89 (STL/36 2.59, z +2.21) while LeBron was well above average but not at that level (1.61, z +1.06). LeBron also played far more foul-averse basketball (PF/36 1.38, z −1.78 vs. 2.73, z −0.74). In raw scoring, Jordan's 29.12 points per 36 minutes is 3.64 higher than LeBron's 25.48, but the era-adjusted gap is only 0.07 standard deviations.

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

Run the **21** tests from the repository root:

```bash
python -m pytest
```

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
