"""Project-wide constants for the NBA archetype clustering pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SEASON_CACHE_DIR = DATA_DIR / "seasons"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = ROOT / "docs"
DOCS_FIGURES_DIR = DOCS_DIR / "figures"

# Full 3-point era: 3PA plus STL/BLK/TOV are available on Basketball-Reference
# season totals starting in 1979-80.
FIRST_BR_YEAR = 1980  # 1979-80
LAST_BR_YEAR = 2026  # 2025-26
SEASON = "2025-26"
SEASON_TYPE = "Regular Season"

# Qualifying rotation player-season cutoff.
MIN_GAMES = 25
MIN_MPG = 15.0

RANDOM_SEED = 42
K_RANGE = range(4, 11)
KMEANS_N_INIT = 15
GMM_N_INIT = 4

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

RAW_META_JSON = DATA_DIR / "fetch_meta.json"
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

FETCH_DELAY_SECONDS = 3.2


def season_label(br_year: int) -> str:
    """Convert a Basketball-Reference ending year to a season label."""
    return f"{br_year - 1}-{str(br_year)[-2:]}"


def season_years() -> list[int]:
    return list(range(FIRST_BR_YEAR, LAST_BR_YEAR + 1))


def br_totals_url(br_year: int) -> str:
    return f"https://www.basketball-reference.com/leagues/NBA_{br_year}_totals.html"


def decade_label(season: str) -> str:
    start = int(season[:4])
    # 1979-80 is the opening season of the 3-point era and is grouped with the 1980s.
    if start < 1980:
        return "1980s"
    decade = (start // 10) * 10
    return f"{decade}s"
