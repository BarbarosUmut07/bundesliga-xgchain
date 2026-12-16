"""Offline tests for src.fetch (no network)."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest

from src import fetch

PLAYER = {c: "1" for c in fetch.PLAYER_COLUMNS} | {
    "player_name": "Test Player", "team_title": "Club A,Club B", "position": "F M S",
    "xG": "2.5", "xGBuildup": "1.25",
}
LEAGUE = {
    "players": [PLAYER],
    "teams": {"1": {"history": [{}] * 14}, "2": {"history": [{}] * 13}},
    "dates": [
        {"isResult": True, "datetime": "2026-12-13 17:30:00"},
        {"isResult": True, "datetime": "2026-12-12 15:30:00"},
        {"isResult": False, "datetime": "2026-12-20 15:30:00"},
    ],
}


def test_maintenance_page_detected() -> None:
    html = '<html><head><link href="/css/errors.css"></head><p>We will come back soon</p></html>'
    assert fetch.is_maintenance_page(html)
    assert not fetch.is_maintenance_page('{"players": []}')


def test_legacy_payload_decoding() -> None:
    payload = r"[{\x22player_name\x22:\x22M\xC3\xBCller\x22}]"
    html = (f"var teamsData = JSON.parse('{payload}');"
            f"var playersData = JSON.parse('{payload}');"
            f"var datesData = JSON.parse('{payload}');")
    data = fetch.parse_legacy_page(html)
    assert data["players"][0]["player_name"] == "Müller"


def test_latest_team() -> None:
    assert fetch.latest_team("Club A,Club B") == "Club B"
    assert fetch.latest_team("Bayern Munich") == "Bayern Munich"


def test_players_frame_types_and_team() -> None:
    df = fetch.players_frame(LEAGUE)
    row = df.iloc[0]
    assert row["team_title"] == "Club B" and row["team_all"] == "Club A,Club B"
    assert row["xG"] == pytest.approx(2.5) and int(row["time"]) == 1


def test_matchday_info() -> None:
    matchday, last = fetch.matchday_info(LEAGUE)
    assert matchday == 14
    assert last == datetime(2026, 12, 13, 17, 30)


def test_validate_rejects_missing_fields() -> None:
    with pytest.raises(fetch.UnderstatUnavailable):
        fetch.validate_league_data({"players": [{"id": "1"}]})


def test_cache_reused_without_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def fake_download(*_args: object) -> dict:
        calls.append(1)
        return LEAGUE

    monkeypatch.setattr(fetch, "download_league", fake_download)
    day = date(2026, 12, 15)
    first = fetch.fetch_league("Bundesliga", 2026, raw_dir=tmp_path, today=day)
    second = fetch.fetch_league("Bundesliga", 2026, raw_dir=tmp_path, today=day)
    third = fetch.fetch_league("Bundesliga", 2026, raw_dir=tmp_path, today=day, refresh=True)
    assert len(calls) == 2
    assert not first.from_cache and second.from_cache and not third.from_cache
    assert first.cache_path.name == "understat_Bundesliga_2026_2026-12-15.json"
