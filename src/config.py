"""Project-wide constants for the NBA archetype clustering pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = ROOT / "docs"
DOCS_FIGURES_DIR = DOCS_DIR / "figures"

SEASON = "2025-26"
SEASON_BR_YEAR = 2026  # Basketball-Reference uses the season ending year
SEASON_TYPE = "Regular Season"

# Qualifying rotation-player cutoff (documented in README).
MIN_GAMES = 25
MIN_MPG = 15.0

RANDOM_SEED = 42
K_RANGE = range(4, 11)
KMEANS_N_INIT = 25
GMM_N_INIT = 8

FEATURE_COLUMNS = [
    "PTS_per36",
    "FGA_per36",
    "FG3A_per36",
    "three_point_rate",
    "FTA_per36",
    "FT_rate",
    "TS_pct",
    "AST_per36",
    "TOV_per36",
    "AST_to_TOV",
    "OREB_per36",
    "DREB_per36",
    "STL_per36",
    "BLK_per36",
    "PF_per36",
]

FEATURE_LABELS = {
    "PTS_per36": "PTS / 36",
    "FGA_per36": "FGA / 36",
    "FG3A_per36": "3PA / 36",
    "three_point_rate": "3P rate",
    "FTA_per36": "FTA / 36",
    "FT_rate": "FT rate",
    "TS_pct": "TS%",
    "AST_per36": "AST / 36",
    "TOV_per36": "TOV / 36",
    "AST_to_TOV": "AST/TOV",
    "OREB_per36": "OREB / 36",
    "DREB_per36": "DREB / 36",
    "STL_per36": "STL / 36",
    "BLK_per36": "BLK / 36",
    "PF_per36": "PF / 36",
}

RAW_TOTALS_CSV = DATA_DIR / "nba_2025_26_player_totals_raw.csv"
RAW_META_JSON = DATA_DIR / "fetch_meta.json"
BR_TOTALS_URL = "https://www.basketball-reference.com/leagues/NBA_2026_totals.html"

COMBINED_TEAM_CODES = {"TOT", "2TM", "3TM", "4TM", "5TM"}

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

NBA_API_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": REQUEST_HEADERS["User-Agent"],
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Connection": "keep-alive",
}
