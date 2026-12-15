"""Download and cache Understat league data.

All knowledge about how Understat serves its data lives in this module, so a
change on the site only needs a fix here.

Current format (checked against the maintained ``understatapi`` library):
``GET https://understat.com/getLeagueData/<league>/<season>`` with the header
``X-Requested-With: XMLHttpRequest`` returns JSON with the keys ``teams``,
``players`` and ``dates``. Older versions of the site embedded the same data in
the league page as ``var playersData = JSON.parse('...')`` with hex-escaped
strings; that is kept as a fallback.
"""
from __future__ import annotations

import argparse
import codecs
import json
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_URL = "https://understat.com"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TIMEOUT_S = 30
DEFAULT_USER_AGENT = "bundesliga-xgchain/0.1 (non-commercial football analysis)"

PLAYER_COLUMNS = [
    "id", "player_name", "team_title", "position", "games", "time", "goals", "npg",
    "xG", "npxG", "assists", "xA", "shots", "key_passes", "xGChain", "xGBuildup",
]
INT_COLUMNS = ["games", "time", "goals", "npg", "assists", "shots", "key_passes"]
FLOAT_COLUMNS = ["xG", "npxG", "xA", "xGChain", "xGBuildup"]

MAINTENANCE_MARKERS = ("we will come back soon", "errors.css")
LEGACY_VAR_RE = r"var\s+{name}\s*=\s*JSON\.parse\('(?P<payload>.*?)'\)"


class UnderstatUnavailable(RuntimeError):
    """Raised when Understat is down or serves an unexpected format."""


@dataclass(frozen=True)
class LeagueSnapshot:
    """Parsed league data plus where it came from."""

    data: dict[str, Any]
    cache_path: Path
    from_cache: bool


# --------------------------------------------------------------------------- #
# Cache helpers
# --------------------------------------------------------------------------- #
def cache_path(league: str, season: int, day: date, raw_dir: Path = RAW_DIR) -> Path:
    """Path of the raw JSON cache for one league/season/fetch date."""
    return raw_dir / f"understat_{league}_{season}_{day.isoformat()}.json"


def latest_cache(league: str, season: int, raw_dir: Path = RAW_DIR) -> Path | None:
    """Most recent cache file for this league/season, or None."""
    files = sorted(raw_dir.glob(f"understat_{league}_{season}_*.json"))
    return files[-1] if files else None


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def is_maintenance_page(body: str) -> bool:
    """True if Understat answered with its 'We will come back soon' page."""
    lowered = body[:30000].lower()
    return any(marker in lowered for marker in MAINTENANCE_MARKERS) and "<html" in lowered


def decode_legacy_payload(payload: str) -> Any:
    """Decode a hex-escaped ``JSON.parse('...')`` string from the old page format."""
    text = codecs.decode(payload, "unicode_escape")
    try:  # \xNN escapes are UTF-8 bytes; re-join them into proper characters
        text = text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return json.loads(text)


def parse_legacy_page(html: str) -> dict[str, Any]:
    """Extract teams/players/dates from the old embedded-script page format."""
    out: dict[str, Any] = {}
    for key, var in (("teams", "teamsData"), ("players", "playersData"), ("dates", "datesData")):
        match = re.search(LEGACY_VAR_RE.format(name=var), html, flags=re.DOTALL)
        if match is None:
            raise UnderstatUnavailable(f"Legacy page format: '{var}' not found.")
        out[key] = decode_legacy_payload(match.group("payload"))
    return out


def validate_league_data(data: Any) -> dict[str, Any]:
    """Check that the league payload has the structure we rely on."""
    if not isinstance(data, dict) or not isinstance(data.get("players"), list):
        raise UnderstatUnavailable("Unexpected response: no 'players' list in league data.")
    if not data["players"]:
        raise UnderstatUnavailable("Understat returned an empty player list.")
    missing = [c for c in PLAYER_COLUMNS if c not in data["players"][0]]
    if missing:
        raise UnderstatUnavailable(f"Player records are missing fields: {missing}")
    return data


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #
def _session(user_agent: str) -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent, "Accept-Language": "en"})
    return session


def _download_ajax(session: requests.Session, league: str, season: int) -> dict[str, Any]:
    """Current format: one AJAX request returning JSON."""
    url = f"{BASE_URL}/getLeagueData/{league}/{season}"
    headers = {
        "X-Requested-With": "XMLHttpRequest",
        "Referer": f"{BASE_URL}/league/{league}/{season}",
        "Accept": "application/json, text/javascript, */*; q=0.01",
    }
    res = session.get(url, headers=headers, timeout=TIMEOUT_S)
    res.raise_for_status()
    if is_maintenance_page(res.text):
        raise UnderstatUnavailable(
            "Understat is showing its maintenance page ('We will come back soon')."
        )
    try:
        return res.json()
    except ValueError as exc:
        raise UnderstatUnavailable(f"{url} did not return JSON.") from exc


def _download_legacy(session: requests.Session, league: str, season: int) -> dict[str, Any]:
    """Old format: data embedded in the league page."""
    res = session.get(f"{BASE_URL}/league/{league}/{season}", timeout=TIMEOUT_S)
    res.raise_for_status()
    if is_maintenance_page(res.text):
        raise UnderstatUnavailable("Understat is showing its maintenance page.")
    return parse_legacy_page(res.text)


def download_league(league: str, season: int, user_agent: str) -> dict[str, Any]:
    """Download league data, trying the AJAX endpoint first and the old page second."""
    session = _session(user_agent)
    try:
        return validate_league_data(_download_ajax(session, league, season))
    except UnderstatUnavailable as ajax_error:
        if "maintenance" in str(ajax_error):
            raise  # the whole site is down; a second request would not help
        try:
            return validate_league_data(_download_legacy(session, league, season))
        except UnderstatUnavailable as legacy_error:
            raise UnderstatUnavailable(
                f"Both formats failed. AJAX: {ajax_error} | Legacy page: {legacy_error}"
            ) from legacy_error


def fetch_league(
    league: str,
    season: int,
    refresh: bool = False,
    user_agent: str = DEFAULT_USER_AGENT,
    raw_dir: Path = RAW_DIR,
    today: date | None = None,
) -> LeagueSnapshot:
    """Return league data, from today's cache if present, otherwise from Understat."""
    today = today or date.today()
    path = cache_path(league, season, today, raw_dir)
    if path.exists() and not refresh:
        return LeagueSnapshot(_read_json(path), path, from_cache=True)
    data = download_league(league, season, user_agent)
    _write_json(path, data)
    return LeagueSnapshot(data, path, from_cache=False)


# --------------------------------------------------------------------------- #
# Tidy output
# --------------------------------------------------------------------------- #
def latest_team(team_title: str) -> str:
    """Understat joins clubs of mid-season transfers with commas; keep the last one."""
    parts = [p.strip() for p in str(team_title).split(",") if p.strip()]
    return parts[-1] if parts else str(team_title)


def players_frame(data: dict[str, Any]) -> pd.DataFrame:
    """Player records as a typed DataFrame with the columns the project needs."""
    df = pd.DataFrame(data["players"])[PLAYER_COLUMNS].copy()
    df["id"] = df["id"].astype(str)
    df[INT_COLUMNS] = df[INT_COLUMNS].apply(pd.to_numeric, errors="coerce").astype("Int64")
    df[FLOAT_COLUMNS] = df[FLOAT_COLUMNS].apply(pd.to_numeric, errors="coerce").astype(float)
    df["team_all"] = df["team_title"]
    df["team_title"] = df["team_title"].map(latest_team)
    return df


def matchday_info(data: dict[str, Any]) -> tuple[int | None, datetime | None]:
    """(Highest number of matches played by any team, kick-off of the latest played match)."""
    teams = data.get("teams") or {}
    played = [len(t.get("history", [])) for t in teams.values()] if isinstance(teams, dict) else []
    matchday = max(played) if played else None
    results = [d for d in data.get("dates", []) if d.get("isResult")]
    stamps = [datetime.fromisoformat(d["datetime"]) for d in results if d.get("datetime")]
    return matchday, (max(stamps) if stamps else None)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and cache Understat league data.")
    parser.add_argument("--league", default="Bundesliga")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--refresh", action="store_true", help="ignore today's cache")
    args = parser.parse_args(argv)
    try:
        snap = fetch_league(args.league, args.season, refresh=args.refresh)
    except (UnderstatUnavailable, requests.RequestException) as exc:
        print(f"ERROR: could not fetch Understat data: {exc}", file=sys.stderr)
        older = latest_cache(args.league, args.season)
        if older is not None:
            print(f"An older cache exists: {older.name} (not used automatically).", file=sys.stderr)
        return 1
    df = players_frame(snap.data)
    matchday, last = matchday_info(snap.data)
    print(f"Source: {'cache' if snap.from_cache else 'download'} -> {snap.cache_path.name}")
    print(f"Players: {len(df)}  |  Teams: {df['team_title'].nunique()}")
    print(f"Matchday: {matchday}  |  Latest match: {last:%d.%m.%Y}" if last else f"Matchday: {matchday}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.head(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
