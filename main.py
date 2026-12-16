"""CLI: python main.py [--refresh] [--hero "Name" | --top N]"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src import archive, fetch, insights, plot, process

TABLE_COLUMNS = ["rank", "player_name", "team_code", "position", "time", "npxG_p90",
                 "xA_p90", "xGBuildup_p90", "involvement_p90", "buildup_share", "xGChain_p90"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bundesliga xGChain graphic.")
    p.add_argument("--refresh", action="store_true", help="re-download even if today's cache exists")
    who = p.add_mutually_exclusive_group()
    who.add_argument("--hero", help="player name (default: config, else the player ranked 1st)")
    who.add_argument("--top", type=int, metavar="N",
                     help="render slides for each of the top N players in one run")
    p.add_argument("--compare", metavar="NAME",
                   help="a second player to highlight next to the hero (not with --top)")
    return p.parse_args(argv)


@dataclass(frozen=True)
class League:
    """Players plus the labels that depend on where the data came from."""

    players: pd.DataFrame
    as_of: date                 # fetch date
    matchday: int | None
    credit: str
    season_end: date | None = None   # last match, when the season is finished


def load_from_archive(args: argparse.Namespace, cfg: dict) -> League:
    d = cfg["data"]
    snap = archive.fetch_archive(d["league"], d["season"], refresh=args.refresh,
                                 user_agent=d["user_agent"])
    rounds, last = archive.season_info(snap)
    print(f"Data: xGTables archive ({'cache' if snap.from_cache else 'download'}), "
          f"{rounds} matches per club, last match {last:%d.%m.%Y}")
    finished = last < snap.fetched_on and bool(d.get("stage"))
    return League(archive.players_frame(snap), snap.fetched_on, rounds, archive.CREDIT,
                  last if finished else None)


def load_from_understat(args: argparse.Namespace, cfg: dict) -> League:
    d = cfg["data"]
    snap = fetch.fetch_league(d["league"], d["season"], refresh=args.refresh,
                              user_agent=d["user_agent"])
    matchday, last = fetch.matchday_info(snap.data)
    print(f"Data: understat.com ({'cache' if snap.from_cache else 'download'}) "
          f"{snap.cache_path.name}, matchday {matchday}")
    as_of = date.fromisoformat(snap.cache_path.stem.rsplit("_", 1)[-1])
    return League(fetch.players_frame(snap.data), as_of, matchday, "Understat")


def load_league(args: argparse.Namespace, cfg: dict) -> League:
    """The configured source; the archive falls back to understat.com, and says so."""
    if cfg["data"].get("source", "xgtables") == "understat":
        return load_from_understat(args, cfg)
    try:
        return load_from_archive(args, cfg)
    except archive.ArchiveUnavailable as exc:
        print(f"xGTables archive failed ({exc}); trying understat.com instead.", file=sys.stderr)
        return load_from_understat(args, cfg)


def print_summary(group: pd.DataFrame, hero: pd.Series, top_n: int) -> None:
    if top_n:
        with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
            print(group[TABLE_COLUMNS].head(top_n).to_string(index=False))
    kpis = insights.hero_kpis(group, hero)
    print(f"\nHero: {hero['player_name']} ({hero['team_code']}), rank {hero['rank']} of {len(group)}")
    for k in kpis:
        print(f"  {k.text:>6}  {k.label:<28} {insights.ordinal(k.rank):>5}  percentile {k.pct:.0%}")
    split = ", ".join(f"{v:.0%}" for v in insights.value_split(hero))
    avg = ", ".join(f"{v:.0%}" for v in insights.group_split(group))
    print(f"  Split npxG/xA/xGBuildup: hero {split} | group avg {avg}")
    print(f"  Headline: {insights.headline(hero, hero['player_name'])}")
    print(f"  Numbers:  {insights.stats_line(group, hero)}")


def render_slides(group: pd.DataFrame, hero: pd.Series, meta: plot.Meta, per_axis: int,
                  compare: pd.Series | None = None) -> None:
    """Both carousel slides for one hero (optionally compared), with the layout check."""
    cmp_line = (f"{insights.surname(compare['player_name'])}: "
                f"{insights.stats_line(group, compare)}"
                if compare is not None else None)
    slides = {
        "slide1": plot.render_slide1(group, hero, insights.headline(hero, hero["player_name"]),
                                     insights.stats_line(group, hero), meta, compare, cmp_line),
        "slide2": plot.render_slide2(group, hero, meta, per_axis, compare),
    }
    stem = hero["player_name"] + (f" vs {compare['player_name']}" if compare is not None else "")
    for name, fig in slides.items():
        for problem in plot.text_problems(fig):
            print(f"  layout check ({name}): {problem}")
        for out in plot.save(fig, process.ROOT / "output", stem, name):
            print(f"Saved {out.relative_to(process.ROOT)}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = process.load_config()
    try:
        league = load_league(args, cfg)
    except (archive.ArchiveUnavailable, fetch.UnderstatUnavailable, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    players = league.players
    flt = cfg["filters"]
    everyone = process.add_metrics(players)
    group = process.build_table(players, flt["min_minutes"], flt["positions"])
    path = process.save_table(group, cfg["data"]["season"])
    print(f"Players: {len(players)} total, {len(group)} after filter "
          f"(>= {flt['min_minutes']} min, {flt['positions']}). Saved {path.relative_to(process.ROOT)}")
    print()
    unmapped = process.unmapped_teams(players["team_title"])
    if unmapped:
        print("Team codes using the fallback (please confirm): "
              + ", ".join(f"{t}={process.team_code(t)}" for t in unmapped) + "\n")
    gcfg = cfg["graphic"]
    meta = plot.Meta(season=cfg["data"]["season"], matchday=league.matchday,
                     as_of=league.as_of, min_minutes=flt["min_minutes"], credit=league.credit,
                     season_end=league.season_end,
                     stage=cfg["data"].get("stage"), handle=gcfg["handle"], top_n=gcfg["top_n"])
    if args.top is not None:
        if args.top < 1:
            print("ERROR: --top needs a number of 1 or more.", file=sys.stderr)
            return 2
        heroes = [row for _, row in group.head(args.top).iterrows()]
    else:
        try:
            heroes = [insights.select_hero(group, args.hero or gcfg["hero"], everyone,
                                           flt["min_minutes"])]
        except insights.HeroError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    compare = None
    if args.compare:
        if args.top is not None:
            print("ERROR: --compare works with one hero, not with --top.", file=sys.stderr)
            return 2
        try:
            compare = insights.select_hero(group, args.compare, everyone, flt["min_minutes"])
        except insights.HeroError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if compare["id"] == heroes[0]["id"]:
            print("ERROR: --compare names the hero; pick another player.", file=sys.stderr)
            return 2
    for hero in heroes:
        print_summary(group, hero, gcfg["top_n"] if hero is heroes[0] else 0)
        if compare is not None:
            print(f"  Compare:  {compare['player_name']}: {insights.stats_line(group, compare)}")
        render_slides(group, hero, meta, gcfg.get("labels_per_axis", 2), compare)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
