"""Understat's archived seasons, as CSV files from the xGTables archive.

understat.com has been offline since November 2026. xGTables publishes
Understat's figures for 2017/18 to 2025/26 as plain CSV files at
``https://www.xgtables.io/history/<league>/<start year>/<file>.csv`` and asks
that published work credits Understat as the source of the figures.

Three files are used, one request each, cached in ``data/raw/`` with the fetch
date in the name:

* ``players.csv``: season totals per player (incl. xg_chain and xg_buildup).
* ``appearances.csv`` and ``fixtures.csv``: only to find the club a player
  last played for, because ``players.csv`` joins the clubs of mid-season
  transfers with a comma in no guaranteed order.

The output of :func:`players_frame` has the same columns as
:func:`src.fetch.players_frame`, so the rest of the pipeline does not care
which source was used.
"""
from __future__ import annotations

import argparse
import io
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from src.fetch import DEFAULT_USER_AGENT, FLOAT_COLUMNS, INT_COLUMNS, PLAYER_COLUMNS, RAW_DIR

BASE_URL = "https://www.xgtables.io/history"
TIMEOUT_S = 60
FILES = ("players", "appearances", "fixtures")
CREDIT = "Understat (via xGTables archive)"

# xGTables column -> Understat column used by the rest of the project
COLUMN_MAP = {
    "player_id": "id", "player": "player_name", "club": "team_title", "position": "position",
    "appearances": "games", "minutes": "time", "goals": "goals", "non_penalty_goals": "npg",
    "xg": "xG", "npxg": "npxG", "assists": "assists", "xa": "xA", "shots": "shots",
    "key_passes": "key_passes", "xg_chain": "xGChain", "xg_buildup": "xGBuildup",
}
REQUIRED = {
    "players": list(COLUMN_MAP),
    "appearances": ["fixture_id", "player_id", "side", "minutes"],
    "fixtures": ["fixture_id", "date", "home", "away"],
}


class ArchiveUnavailable(RuntimeError):
    """Raised when the archive cannot be reached or its format changed."""


@dataclass(frozen=True)
class ArchiveSnapshot:
    """The three raw tables plus where they came from."""

    tables: dict[str, pd.DataFrame]
    paths: dict[str, Path]
    from_cache: bool
    fetched_on: date


def league_slug(league: str) -> str:
    """'Bundesliga' -> 'bundesliga', 'La Liga' -> 'la-liga', 'EPL' -> 'epl'."""
    return "-".join(league.lower().split())


def cache_path(league: str, season: int, file: str, day: date, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / f"xgtables_{league_slug(league)}_{season}_{file}_{day.isoformat()}.csv"


def file_url(league: str, season: int, file: str) -> str:
    return f"{BASE_URL}/{league_slug(league)}/{season}/{file}.csv"


def validate(file: str, df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED[file] if c not in df.columns]
    if df.empty or missing:
        raise ArchiveUnavailable(f"{file}.csv has an unexpected format (missing: {missing})")
    return df


def _download(session: requests.Session, url: str) -> str:
    resp = session.get(url, timeout=TIMEOUT_S)
    if resp.status_code != 200:
        raise ArchiveUnavailable(f"{url} returned HTTP {resp.status_code}")
    if "csv" not in resp.headers.get("Content-Type", "") and not resp.text.startswith("provider,"):
        raise ArchiveUnavailable(f"{url} did not return a CSV file")
    return resp.text


def fetch_archive(league: str, season: int, refresh: bool = False,
                  user_agent: str = DEFAULT_USER_AGENT, raw_dir: Path = RAW_DIR,
                  today: date | None = None) -> ArchiveSnapshot:
    """Read today's cached CSVs, or download them (one request per file)."""
    today = today or date.today()
    paths = {f: cache_path(league, season, f, today, raw_dir) for f in FILES}
    from_cache = not refresh and all(p.exists() for p in paths.values())
    if not from_cache:
        raw_dir.mkdir(parents=True, exist_ok=True)
        session = requests.Session()
        session.headers.update({"User-Agent": user_agent, "Accept": "text/csv"})
        for file, path in paths.items():
            try:
                text = _download(session, file_url(league, season, file))
            except requests.RequestException as exc:
                raise ArchiveUnavailable(f"could not reach the xGTables archive: {exc}") from exc
            validate(file, pd.read_csv(io.StringIO(text)))
            path.write_text(text, encoding="utf-8")
    tables = {f: validate(f, pd.read_csv(p)) for f, p in paths.items()}
    return ArchiveSnapshot(tables, paths, from_cache, today)


def last_clubs(appearances: pd.DataFrame, fixtures: pd.DataFrame) -> pd.Series:
    """Club of each player's most recent appearance with minutes, indexed by player id."""
    fx = fixtures[["fixture_id", "date", "home", "away"]]
    apps = appearances[appearances["minutes"] > 0].merge(fx, on="fixture_id", how="inner")
    apps["club"] = apps["home"].where(apps["side"] == "h", apps["away"])
    apps = apps.sort_values(["date", "fixture_id"])
    last = apps.groupby("player_id")["club"].last()
    last.index = last.index.astype(str)
    return last


def players_frame(snap: ArchiveSnapshot) -> pd.DataFrame:
    """Players in the same shape as ``src.fetch.players_frame``."""
    df = snap.tables["players"].rename(columns=COLUMN_MAP)[PLAYER_COLUMNS].copy()
    df["id"] = df["id"].astype(str)
    df[INT_COLUMNS] = df[INT_COLUMNS].apply(pd.to_numeric, errors="coerce").astype("Int64")
    df[FLOAT_COLUMNS] = df[FLOAT_COLUMNS].apply(pd.to_numeric, errors="coerce").astype(float)
    df["team_all"] = df["team_title"]
    last = df["id"].map(last_clubs(snap.tables["appearances"], snap.tables["fixtures"]))
    # fall back to the last listed club if a player has no appearance rows
    df["team_title"] = last.fillna(df["team_title"].str.split(",").str[-1].str.strip())
    return df


def season_info(snap: ArchiveSnapshot) -> tuple[int, date]:
    """(Matches per club, date of the last match) from fixtures.csv."""
    fx = snap.tables["fixtures"]
    per_club = pd.concat([fx["home"], fx["away"]]).value_counts()
    return int(per_club.max()), date.fromisoformat(str(fx["date"].max()))


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and cache the xGTables Understat archive.")
    parser.add_argument("--league", default="Bundesliga")
    parser.add_argument("--season", type=int, default=2025)
    parser.add_argument("--refresh", action="store_true", help="ignore today's cache")
    args = parser.parse_args(argv)
    try:
        snap = fetch_archive(args.league, args.season, refresh=args.refresh)
    except ArchiveUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    df = players_frame(snap)
    rounds, last = season_info(snap)
    print(f"Source: {'cache' if snap.from_cache else 'download'} -> "
          + ", ".join(p.name for p in snap.paths.values()))
    print(f"Players: {len(df)}  |  Clubs: {df['team_title'].nunique()}  |  "
          f"Matches per club: {rounds}  |  Last match: {last:%d.%m.%Y}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.head(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
