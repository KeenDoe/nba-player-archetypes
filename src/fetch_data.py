"""Fetch and cache real 2025-26 NBA regular-season player totals."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.config import (
    BR_TOTALS_URL,
    COMBINED_TEAM_CODES,
    DATA_DIR,
    NBA_API_HEADERS,
    RAW_META_JSON,
    RAW_TOTALS_CSV,
    REQUEST_HEADERS,
    SEASON,
    SEASON_TYPE,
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


def fetch_basketball_reference_totals(timeout: int = 45) -> pd.DataFrame:
    """Download the Basketball-Reference season totals table, including 2TM/3TM rows."""
    response = requests.get(BR_TOTALS_URL, headers=REQUEST_HEADERS, timeout=timeout)
    response.raise_for_status()
    response.encoding = "utf-8"
    soup = BeautifulSoup(response.text, "lxml")
    table = soup.find("table", id="totals_stats")
    if table is None:
        raise RuntimeError("Basketball-Reference totals table #totals_stats was not found.")

    rows: list[dict[str, Any]] = []
    body = table.find("tbody")
    if body is None:
        raise RuntimeError("Basketball-Reference totals table has no tbody.")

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
        record["SOURCE_ROW"] = "basketball-reference"
        rows.append(record)

    if not rows:
        raise RuntimeError("Basketball-Reference totals table parsed to zero player rows.")

    frame = pd.DataFrame(rows)
    for col in NUMERIC_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["PLAYER_NAME", "GP", "MIN"]).reset_index(drop=True)
    return frame


def fetch_nba_api_totals(timeout: int = 20) -> pd.DataFrame:
    """Attempt the official NBA Stats endpoint via nba_api (may be blocked)."""
    from nba_api.stats.endpoints import leaguedashplayerstats

    stats = leaguedashplayerstats.LeagueDashPlayerStats(
        season=SEASON,
        per_mode_detailed="Totals",
        measure_type_detailed_defense="Base",
        season_type_all_star=SEASON_TYPE,
        headers=NBA_API_HEADERS,
        timeout=timeout,
    )
    frame = stats.get_data_frames()[0].copy()
    if frame.empty:
        raise RuntimeError("nba_api LeagueDashPlayerStats returned no rows.")
    keep = [
        "PLAYER_ID",
        "PLAYER_NAME",
        "TEAM_ABBREVIATION",
        "AGE",
        "GP",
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
    missing = [c for c in keep if c not in frame.columns]
    if missing:
        raise RuntimeError(f"nba_api response missing columns: {missing}")
    out = frame[keep].copy()
    out["POS"] = pd.NA
    out["GS"] = pd.NA
    out["SOURCE_ROW"] = "nba_api"
    return out


def fetch_raw_totals(force: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load cached raw totals or download a complete 2025-26 regular-season table."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_TOTALS_CSV.exists() and RAW_META_JSON.exists() and not force:
        frame = pd.read_csv(RAW_TOTALS_CSV)
        meta = json.loads(RAW_META_JSON.read_text(encoding="utf-8"))
        return frame, meta

    errors: list[str] = []
    frame: pd.DataFrame | None = None
    source = None
    source_url = None

    # Prefer Basketball-Reference: complete season, traditional positions, and
    # combined 2TM/3TM/4TM lines for traded players. nba_api is tried as a
    # secondary official source if Basketball-Reference is unavailable.
    try:
        frame = fetch_basketball_reference_totals()
        source = "Basketball-Reference"
        source_url = BR_TOTALS_URL
    except Exception as exc:  # noqa: BLE001 — fallback path is intentional
        errors.append(f"Basketball-Reference: {type(exc).__name__}: {exc}")

    if frame is None:
        try:
            frame = fetch_nba_api_totals()
            source = "nba_api / stats.nba.com"
            source_url = "https://stats.nba.com/stats/leaguedashplayerstats"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"nba_api: {type(exc).__name__}: {exc}")

    if frame is None or source is None:
        raise RuntimeError(
            "Unable to download real 2025-26 NBA player stats. " + " | ".join(errors)
        )

    meta = {
        "season": SEASON,
        "season_type": SEASON_TYPE,
        "source": source,
        "source_url": source_url,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_rows": int(len(frame)),
        "notes": (
            "Raw table includes per-team split rows for traded players plus "
            "combined 2TM/3TM/4TM (or TOT) season lines when the source provides them."
        ),
        "fallback_errors": errors,
    }
    frame.to_csv(RAW_TOTALS_CSV, index=False)
    RAW_META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return frame, meta


def collapse_traded_players(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep one season line per player, preferring combined TOT/2TM/3TM/4TM rows."""
    frame = raw.copy()
    frame["PLAYER_NAME"] = frame["PLAYER_NAME"].astype(str).str.strip()
    frame["TEAM_ABBREVIATION"] = frame["TEAM_ABBREVIATION"].astype(str).str.strip()
    frame = frame[frame["PLAYER_NAME"].ne("") & frame["PLAYER_NAME"].ne("League Average")]

    if "PLAYER_ID" not in frame.columns:
        frame["PLAYER_ID"] = pd.NA
    frame["PLAYER_ID"] = frame["PLAYER_ID"].astype("string")

    key = frame["PLAYER_ID"].fillna(frame["PLAYER_NAME"])
    frame = frame.assign(_player_key=key)

    combined_mask = frame["TEAM_ABBREVIATION"].isin(COMBINED_TEAM_CODES)
    combined = frame[combined_mask].copy()
    splits = frame[~combined_mask].copy()

    team_lists = (
        splits.groupby("_player_key")["TEAM_ABBREVIATION"]
        .apply(lambda s: "/".join(dict.fromkeys(s.tolist())))
        .to_dict()
    )

    traded_keys = set(combined["_player_key"])
    kept_splits = splits[~splits["_player_key"].isin(traded_keys)].copy()

    combined["TEAM_ABBREVIATION"] = combined["_player_key"].map(
        lambda k: team_lists.get(k, "TOT")
    )
    combined["TRADED"] = True
    kept_splits["TRADED"] = False

    collapsed = pd.concat([combined, kept_splits], ignore_index=True)
    collapsed = collapsed.drop_duplicates(subset=["_player_key"], keep="first")
    collapsed = collapsed.drop(columns=["_player_key"]).reset_index(drop=True)

    if collapsed["PLAYER_NAME"].duplicated().any() and collapsed["PLAYER_ID"].notna().all():
        collapsed = collapsed.drop_duplicates(subset=["PLAYER_ID"], keep="first")

    return collapsed.reset_index(drop=True)


def filter_qualifying_players(
    players: pd.DataFrame,
    min_games: int,
    min_mpg: float,
) -> pd.DataFrame:
    """Keep rotation players meeting games-played and minutes-per-game cutoffs."""
    frame = players.copy()
    frame["MPG"] = frame["MIN"] / frame["GP"]
    qualified = frame[(frame["GP"] >= min_games) & (frame["MPG"] >= min_mpg)].copy()
    return qualified.reset_index(drop=True)
