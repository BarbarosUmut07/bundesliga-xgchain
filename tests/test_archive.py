"""Offline tests for the xGTables archive reader (inline fixtures, no network)."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src import archive


def _snapshot() -> archive.ArchiveSnapshot:
    players = pd.DataFrame([{
        "player_id": 1, "player": "Thomas Müller", "club": "Club B,Club A", "position": "F M S",
        "appearances": 2, "minutes": 180, "goals": 1, "non_penalty_goals": 1, "xg": 0.9,
        "npxg": 0.9, "assists": 0, "xa": 0.3, "shots": 4, "key_passes": 2, "xg_chain": 1.5,
        "xg_buildup": 0.4}])
    fixtures = pd.DataFrame({"fixture_id": [10, 11], "date": ["2026-01-10", "2026-03-01"],
                             "home": ["Club A", "Club C"], "away": ["Club D", "Club B"]})
    apps = pd.DataFrame({"fixture_id": [11, 10], "player_id": [1, 1], "side": ["a", "h"],
                         "minutes": [90, 90]})
    return archive.ArchiveSnapshot({"players": players, "appearances": apps,
                                    "fixtures": fixtures}, {}, True, date(2026, 12, 16))


def test_players_frame_maps_columns_and_latest_club() -> None:
    df = archive.players_frame(_snapshot())
    row = df.iloc[0]
    assert row["id"] == "1" and row["player_name"] == "Thomas Müller"
    assert row["time"] == 180 and row["xGChain"] == pytest.approx(1.5)
    assert row["xGBuildup"] == pytest.approx(0.4) and row["npxG"] == pytest.approx(0.9)
    # listed as "Club B,Club A", but the most recent appearance (1 March) was for Club B
    assert row["team_title"] == "Club B" and row["team_all"] == "Club B,Club A"


def test_season_info() -> None:
    assert archive.season_info(_snapshot()) == (1, date(2026, 3, 1))


def test_validate_rejects_changed_format() -> None:
    with pytest.raises(archive.ArchiveUnavailable, match="unexpected format"):
        archive.validate("players", pd.DataFrame({"player": ["x"]}))


def test_urls_and_cache_names() -> None:
    assert archive.file_url("Bundesliga", 2025, "players") == \
        "https://www.xgtables.io/history/bundesliga/2025/players.csv"
    assert archive.cache_path("Bundesliga", 2025, "players", date(2026, 12, 16)).name == \
        "xgtables_bundesliga_2025_players_2026-12-16.csv"
