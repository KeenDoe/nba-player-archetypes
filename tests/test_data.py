"""Data cleaning: traded-player collapse and rotation-player filters."""

from pathlib import Path

import pandas as pd

from src.config import MIN_GAMES, MIN_MPG
from src.fetch_data import collapse_traded_players, filter_qualifying_players

FIXTURE = Path(__file__).parent / "fixtures" / "sample_totals.csv"


def _raw() -> pd.DataFrame:
    return pd.read_csv(FIXTURE)


def test_collapse_keeps_one_row_per_player_and_prefers_combined_line():
    raw = _raw()
    collapsed = collapse_traded_players(raw)

    assert collapsed["PLAYER_NAME"].is_unique
    harden = collapsed[collapsed["PLAYER_NAME"] == "James Harden"]
    assert len(harden) == 1
    # Combined 2TM line, not a single-team split.
    assert int(harden.iloc[0]["GP"]) == 70
    assert int(harden.iloc[0]["PTS"]) == 1652
    assert bool(harden.iloc[0]["TRADED"]) is True
    assert "LAC" in str(harden.iloc[0]["TEAM_ABBREVIATION"])
    assert "CLE" in str(harden.iloc[0]["TEAM_ABBREVIATION"])


def test_collapse_drops_split_rows_for_traded_players():
    collapsed = collapse_traded_players(_raw())
    harden_teams = set(
        collapsed.loc[collapsed["PLAYER_NAME"] == "James Harden", "TEAM_ABBREVIATION"]
    )
    assert "2TM" not in harden_teams
    assert collapsed["PLAYER_NAME"].value_counts().max() == 1


def test_filter_applies_games_and_minutes_cutoffs():
    collapsed = collapse_traded_players(_raw())
    qualified = filter_qualifying_players(collapsed, MIN_GAMES, MIN_MPG)

    assert (qualified["GP"] >= MIN_GAMES).all()
    assert (qualified["MPG"] >= MIN_MPG).all()
    assert "Ayo Dosunmu" not in set(qualified["PLAYER_NAME"])
    assert "Nikola Jokić" in set(qualified["PLAYER_NAME"])
    assert "James Harden" in set(qualified["PLAYER_NAME"])
    assert qualified["PLAYER_NAME"].is_unique
