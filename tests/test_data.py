"""Data cleaning: traded-player collapse and rotation-player filters."""

from pathlib import Path

import pandas as pd

from src.config import MIN_GAMES, MIN_MPG
from src.fetch_data import collapse_traded_players, filter_qualifying_players

FIXTURE = Path(__file__).parent / "fixtures" / "sample_totals.csv"
MULTI = Path(__file__).parent / "fixtures" / "sample_multiseason.csv"


def _raw() -> pd.DataFrame:
    frame = pd.read_csv(FIXTURE)
    if "SEASON" not in frame.columns:
        frame["SEASON"] = "2025-26"
    return frame


def test_collapse_keeps_one_row_per_player_and_prefers_combined_line():
    collapsed = collapse_traded_players(_raw())
    assert collapsed["PLAYER_NAME"].is_unique
    harden = collapsed[collapsed["PLAYER_NAME"] == "James Harden"]
    assert len(harden) == 1
    assert int(harden.iloc[0]["GP"]) == 70
    assert int(harden.iloc[0]["PTS"]) == 1652
    assert bool(harden.iloc[0]["TRADED"]) is True
    assert "LAC" in str(harden.iloc[0]["TEAM_ABBREVIATION"])
    assert "CLE" in str(harden.iloc[0]["TEAM_ABBREVIATION"])


def test_multiseason_collapse_keeps_one_row_per_player_season():
    raw = pd.read_csv(MULTI)
    collapsed = collapse_traded_players(raw)
    assert not collapsed.duplicated(["SEASON", "PLAYER_ID"]).any()
    harden_2026 = collapsed[
        (collapsed["PLAYER_NAME"] == "James Harden") & (collapsed["SEASON"] == "2025-26")
    ]
    harden_2019 = collapsed[
        (collapsed["PLAYER_NAME"] == "James Harden") & (collapsed["SEASON"] == "2018-19")
    ]
    assert len(harden_2026) == 1
    assert len(harden_2019) == 1
    assert int(harden_2026.iloc[0]["PTS"]) == 1652
    assert int(harden_2019.iloc[0]["GP"]) == 78


def test_filter_applies_games_and_minutes_cutoffs():
    collapsed = collapse_traded_players(_raw())
    qualified = filter_qualifying_players(collapsed, MIN_GAMES, MIN_MPG)
    assert (qualified["GP"] >= MIN_GAMES).all()
    assert (qualified["MPG"] >= MIN_MPG).all()
    assert "Ayo Dosunmu" not in set(qualified["PLAYER_NAME"])
    assert "Nikola Jokić" in set(qualified["PLAYER_NAME"])
    assert "James Harden" in set(qualified["PLAYER_NAME"])
