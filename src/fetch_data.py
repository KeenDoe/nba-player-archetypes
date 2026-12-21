"""Fetch and cache real NBA regular-season player totals, 1979-80 through 2025-26."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.config import (
    COMBINED_TEAM_CODES,
    DATA_DIR,
    FETCH_DELAY_SECONDS,
    RAW_META_JSON,
    REQUEST_HEADERS,
    SEASON_CACHE_DIR,
    SEASON_TYPE,
    br_totals_url,
    season_label,
    season_years,
)

BR_COLUMN_MAP = {
    "name_display": "PLAYER_NAME",
    "age": "AGE",
    "team_name_abbr": "TEAM_ABBREVIATION",
    "pos": "POS",
    "games": "GP",
    "games_started": "GS",
    "mp": "MIN",
    "fg": "FGM",
    "fga": "FGA",
    "fg_pct": "FG_PCT",
    "fg3": "FG3M",
    "fg3a": "FG3A",
    "fg3_pct": "FG3_PCT",
    "ft": "FTM",
    "fta": "FTA",
    "ft_pct": "FT_PCT",
    "orb": "OREB",
    "drb": "DREB",
    "trb": "REB",
    "ast": "AST",
    "stl": "STL",
    "blk": "BLK",
    "tov": "TOV",
    "pf": "PF",
    "pts": "PTS",
}

NUMERIC_COLUMNS = [
    "AGE",
    "GP",
    "GS",
    "MIN",
    "FGM",
    "FGA",
    "FG_PCT",
    "FG3M",
    "FG3A",
    "FG3_PCT",
    "FTM",
    "FTA",
    "FT_PCT",
    "OREB",
    "DREB",
    "REB",
    "AST",
    "STL",
    "BLK",
    "TOV",
    "PF",
    "PTS",
]


def _player_id_from_href(href: str | None) -> str | None:
    if not href:
        return None
    slug = href.rstrip("/").split("/")[-1]
    return slug.replace(".html", "") or None


def parse_totals_html(html: str, season: str) -> pd.DataFrame:
    """Parse a Basketball-Reference season totals page into a raw player table."""
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", id="totals_stats")
    if table is None:
        raise RuntimeError(f"Basketball-Reference totals table missing for {season}.")
    body = table.find("tbody")
    if body is None:
        raise RuntimeError(f"Basketball-Reference totals table has no tbody for {season}.")

    rows: list[dict[str, Any]] = []
    for tr in body.find_all("tr"):
        classes = tr.get("class") or []
        if "thead" in classes:
            continue
        cells = {
            td.get("data-stat"): td.get_text(strip=True)
            for td in tr.find_all(["th", "td"])
        }
        name = cells.get("name_display") or cells.get("player")
        if not name or name in {"Player", "League Average"}:
            continue
        link = tr.find("a")
        href = link.get("href") if link else None
        record = {BR_COLUMN_MAP[src]: cells.get(src, "") for src in BR_COLUMN_MAP}
        record["PLAYER_NAME"] = name
        record["PLAYER_ID"] = _player_id_from_href(href)
        record["SEASON"] = season
        record["SOURCE_ROW"] = "basketball-reference"
        rows.append(record)

    if not rows:
        raise RuntimeError(f"Basketball-Reference totals parsed to zero rows for {season}.")

    frame = pd.DataFrame(rows)
    for col in NUMERIC_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    required = ["PLAYER_NAME", "GP", "MIN", "FGA", "FG3A", "STL", "BLK", "TOV"]
    missing_required = [c for c in required if frame[c].isna().all()]
    if missing_required:
        raise RuntimeError(f"{season} is missing required columns: {missing_required}")
    frame = frame.dropna(subset=["PLAYER_NAME", "GP", "MIN"]).reset_index(drop=True)
    return frame


def fetch_season_totals(br_year: int, timeout: int = 45, retries: int = 5) -> pd.DataFrame:
    """Download one Basketball-Reference season totals table."""
    season = season_label(br_year)
    url = br_totals_url(br_year)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
            if response.status_code == 429:
                wait = min(60, 8 * attempt)
                time.sleep(wait)
                continue
            response.raise_for_status()
            response.encoding = "utf-8"
            return parse_totals_html(response.text, season)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(min(30, 3 * attempt))
    raise RuntimeError(f"Failed to download {season} from {url}: {last_error}")


def season_cache_path(br_year: int):
    return SEASON_CACHE_DIR / f"nba_{br_year}_totals_raw.csv"


def fetch_all_seasons(force: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load cached season tables or download the full 1979-80 to 2025-26 span."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SEASON_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    season_rows: dict[str, int] = {}
    downloaded = 0
    years = season_years()

    for i, year in enumerate(years):
        cache_path = season_cache_path(year)
        season = season_label(year)
        if cache_path.exists() and not force:
            frame = pd.read_csv(cache_path)
        else:
            if downloaded:
                time.sleep(FETCH_DELAY_SECONDS)
            frame = fetch_season_totals(year)
            frame.to_csv(cache_path, index=False)
            downloaded += 1
            print(f"Downloaded {season}: {len(frame)} raw rows")
        if "SEASON" not in frame.columns:
            frame["SEASON"] = season
        season_rows[season] = int(len(frame))
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    meta = {
        "season_start": season_label(years[0]),
        "season_end": season_label(years[-1]),
        "n_seasons": len(years),
        "season_type": SEASON_TYPE,
        "source": "Basketball-Reference",
        "source_url_template": "https://www.basketball-reference.com/leagues/NBA_{year}_totals.html",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_rows": int(len(combined)),
        "season_raw_rows": season_rows,
        "notes": (
            "Each season table includes per-team split rows for traded players plus "
            "combined 2TM/3TM/4TM/TOT lines. 1979-80 is the first NBA season with the "
            "three-point line; Basketball-Reference season totals for 1979-80 through "
            "2025-26 include 3PA, STL, BLK, and TOV."
        ),
    }
    RAW_META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return combined, meta


def collapse_traded_players(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep one season line per (player, season), preferring combined team rows."""
    frame = raw.copy()
    frame["PLAYER_NAME"] = frame["PLAYER_NAME"].astype(str).str.strip()
    frame["TEAM_ABBREVIATION"] = frame["TEAM_ABBREVIATION"].astype(str).str.strip()
    frame["SEASON"] = frame["SEASON"].astype(str)
    frame = frame[frame["PLAYER_NAME"].ne("") & frame["PLAYER_NAME"].ne("League Average")]

    if "PLAYER_ID" not in frame.columns:
        frame["PLAYER_ID"] = pd.NA
    frame["PLAYER_ID"] = frame["PLAYER_ID"].astype("string")
    key = frame["PLAYER_ID"].fillna(frame["PLAYER_NAME"])
    frame = frame.assign(_player_key=key, _season_key=frame["SEASON"] + "||" + key)

    combined_mask = frame["TEAM_ABBREVIATION"].isin(COMBINED_TEAM_CODES)
    combined = frame[combined_mask].copy()
    splits = frame[~combined_mask].copy()

    team_lists = (
        splits.groupby("_season_key")["TEAM_ABBREVIATION"]
        .apply(lambda s: "/".join(dict.fromkeys(s.tolist())))
        .to_dict()
    )

    traded_keys = set(combined["_season_key"])
    kept_splits = splits[~splits["_season_key"].isin(traded_keys)].copy()

    combined["TEAM_ABBREVIATION"] = combined["_season_key"].map(
        lambda k: team_lists.get(k, "TOT")
    )
    combined["TRADED"] = True
    kept_splits["TRADED"] = False

    collapsed = pd.concat([combined, kept_splits], ignore_index=True)
    collapsed = collapsed.drop_duplicates(subset=["_season_key"], keep="first")
    collapsed = collapsed.drop(columns=["_player_key", "_season_key"]).reset_index(drop=True)
    return collapsed


def filter_qualifying_players(
    players: pd.DataFrame,
    min_games: int,
    min_mpg: float,
) -> pd.DataFrame:
    """Keep rotation player-seasons meeting games and minutes cutoffs."""
    frame = players.copy()
    frame["MPG"] = frame["MIN"] / frame["GP"]
    qualified = frame[(frame["GP"] >= min_games) & (frame["MPG"] >= min_mpg)].copy()
    qualified = qualified[qualified["MIN"] > 0].copy()
    return qualified.reset_index(drop=True)
