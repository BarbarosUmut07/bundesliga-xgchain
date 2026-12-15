"""CLI: python main.py [--refresh] [--hero "Name"] [--layout 4x5|16x9|both] [--sample]"""
from __future__ import annotations

import argparse
import sys
from datetime import date

import pandas as pd

from src import fetch, insights, plot, process
from src.sample import make_sample_league

TABLE_COLUMNS = ["rank", "player_name", "team_code", "position", "time", "npxG_p90",
                 "xA_p90", "xGBuildup_p90", "involvement_p90", "buildup_share", "xGChain_p90"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bundesliga xGChain graphic.")
    p.add_argument("--refresh", action="store_true", help="re-download even if today's cache exists")
    p.add_argument("--hero", help="player name (default: config, else the player ranked 1st)")
    p.add_argument("--layout", choices=["4x5", "16x9", "both"], default="both")
    p.add_argument("--sample", action="store_true",
                   help="use FAKE synthetic data (development only, never publish)")
    return p.parse_args(argv)


def load_league(args: argparse.Namespace, cfg: dict) -> tuple[dict, date]:
    """League payload and the date it was fetched."""
    if args.sample:
        print("!! SAMPLE MODE: synthetic players and teams, not real data !!\n")
        return make_sample_league(), date.today()
    snap = fetch.fetch_league(cfg["data"]["league"], cfg["data"]["season"],
                              refresh=args.refresh, user_agent=cfg["data"]["user_agent"])
    print(f"Data: {'cache' if snap.from_cache else 'download'} {snap.cache_path.name}")
    return snap.data, date.fromisoformat(snap.cache_path.stem.rsplit("_", 1)[-1])


def print_summary(group: pd.DataFrame, hero: pd.Series, top_n: int) -> None:
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(group[TABLE_COLUMNS].head(top_n).to_string(index=False))
    kpis = insights.hero_kpis(group, hero)
    print(f"\nHero: {hero['player_name']} ({hero['team_code']}), rank {hero['rank']} of {len(group)}")
    for k in kpis:
        print(f"  {k.text:>6}  {k.label:<28} {insights.ordinal(k.rank):>5}  percentile {k.pct:.0%}")
    split = ", ".join(f"{v:.0%}" for v in insights.value_split(hero))
    avg = ", ".join(f"{v:.0%}" for v in insights.group_split(group))
    print(f"  Split npxG/xA/xGBuildup: hero {split} | group avg {avg}")
    print(f"  Headline: {insights.headline(hero)}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = process.load_config()
    try:
        data, as_of = load_league(args, cfg)
    except (fetch.UnderstatUnavailable, Exception) as exc:  # noqa: BLE001 - report and exit
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    players = fetch.players_frame(data)
    matchday, last = fetch.matchday_info(data)
    flt = cfg["filters"]
    everyone = process.add_metrics(players)
    group = process.build_table(players, flt["min_minutes"], flt["positions"])
    path = process.save_table(group, cfg["data"]["season"], sample=args.sample)
    print(f"Players: {len(players)} total, {len(group)} after filter "
          f"(>= {flt['min_minutes']} min, {flt['positions']}). Saved {path.relative_to(process.ROOT)}")
    print(f"Matchday {matchday}, latest match {last:%d.%m.%Y}\n" if last else "")
    unmapped = process.unmapped_teams(players["team_title"])
    if unmapped:
        print("Team codes using the fallback (please confirm): "
              + ", ".join(f"{t}={process.team_code(t)}" for t in unmapped) + "\n")
    try:
        hero = insights.select_hero(group, args.hero or cfg["graphic"]["hero"],
                                    everyone, flt["min_minutes"])
    except insights.HeroError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print_summary(group, hero, cfg["graphic"]["top_n"])
    gcfg = cfg["graphic"]
    meta = plot.Meta(matchday=matchday, as_of=as_of, min_minutes=flt["min_minutes"],
                     accent=gcfg["accent"], handle=gcfg["handle"],
                     highlights=tuple(gcfg.get("highlights") or ()), top_n=gcfg["top_n"],
                     n_labels=gcfg["n_labels"], sample=args.sample)
    wanted = ["4x5", "16x9"] if args.layout == "both" else [args.layout]
    for name in wanted:
        if name not in plot.LAYOUTS:
            print(f"Layout {name!r} is built after the portrait version is approved; skipped.")
            continue
        fig = plot.render(group, hero, insights.hero_kpis(group, hero),
                          insights.headline(hero), meta, plot.LAYOUTS[name])
        for problem in plot.text_problems(fig):
            print(f"  layout check ({name}): {problem}")
        for out in plot.save(fig, process.ROOT / "output", hero["player_name"], name, args.sample):
            print(f"Saved {out.relative_to(process.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
