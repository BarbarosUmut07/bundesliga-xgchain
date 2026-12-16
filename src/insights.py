"""KPI values and ranks for the hero, plus the data-driven takeaway sentence."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import pandas as pd


class HeroError(ValueError):
    """The requested hero cannot be used (not found, ambiguous or filtered out)."""


@dataclass(frozen=True)
class Kpi:
    value: float
    text: str          # formatted value, e.g. "0.84" or "48%"
    label: str
    rank: int
    n: int
    pct: float = 0.0   # percentile within the group, 0..1


def ordinal(n: int) -> str:
    """1 -> '1st', 2 -> '2nd', 11 -> '11th', 23 -> '23rd'."""
    if n < 0:
        raise ValueError("ordinal() needs a non-negative integer")
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


class AmbiguousPlayer(HeroError):
    """More than one player matches the given name."""


def _norm(text: str) -> str:
    """Lowercase, accent-free version of a name for matching."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold().strip()


def find_player(df: pd.DataFrame, name: str) -> pd.Series:
    """Exact (accent/case-insensitive) match first, then a unique substring match."""
    keys = df["player_name"].map(_norm)
    target = _norm(name)
    hits = df[keys == target]
    if hits.empty:
        hits = df[keys.str.contains(target, regex=False)]
    if len(hits) == 1:
        return hits.iloc[0]
    if hits.empty:
        raise HeroError(f"No player matching {name!r}.")
    raise AmbiguousPlayer(f"{name!r} matches {len(hits)} players: "
                          f"{', '.join(hits['player_name'].head(5))}. Use the full name.")


def select_hero(group: pd.DataFrame, name: str | None, everyone: pd.DataFrame | None = None,
                min_minutes: int | None = None) -> pd.Series:
    """Hero row from the ranked group; default is the player ranked 1st.

    If the name exists in ``everyone`` but not in ``group``, explain why.
    """
    if not name:
        return group.iloc[0]
    try:
        return find_player(group, name)
    except AmbiguousPlayer:
        raise
    except HeroError:
        if everyone is None:
            raise
        try:
            row = find_player(everyone, name)
        except AmbiguousPlayer:
            raise
        except HeroError:
            raise HeroError(f"No player matching {name!r} in the data.") from None
        mins = int(row["time"])
        if min_minutes is not None and mins < min_minutes:
            reason = f"has {mins} minutes, below the {min_minutes}-minute threshold"
        else:
            reason = f"is outside the position filter (position {row['position']!r})"
        raise HeroError(f"{row['player_name']} {reason}.") from None


def rank_of(group: pd.DataFrame, column: str, player_id: str) -> int:
    """1-based rank (higher value = better, ties share the best rank)."""
    ranks = group[column].rank(method="min", ascending=False)
    return int(ranks[group["id"] == player_id].iloc[0])


def percentile(group: pd.DataFrame, column: str, player_id: str) -> float:
    """Share of the group the player is ahead of: 1.0 for 1st, 0.0 for last."""
    n = len(group)
    if n <= 1:
        return 1.0
    return (n - rank_of(group, column, player_id)) / (n - 1)


def hero_kpis(group: pd.DataFrame, hero: pd.Series) -> list[Kpi]:
    """The three percentile bars of the hero card."""
    n, pid = len(group), hero["id"]
    return [
        Kpi(hero["involvement_p90"], f"{hero['involvement_p90']:.2f}",
            "Attacking involvement / 90", rank_of(group, "involvement_p90", pid), n,
            percentile(group, "involvement_p90", pid)),
        Kpi(hero["xGBuildup_p90"], f"{hero['xGBuildup_p90']:.2f}",
            "xGBuildup / 90", rank_of(group, "xGBuildup_p90", pid), n,
            percentile(group, "xGBuildup_p90", pid)),
        Kpi(hero["buildup_share"], f"{hero['buildup_share']:.0%}",
            "Buildup share", rank_of(group, "buildup_share", pid), n,
            percentile(group, "buildup_share", pid)),
    ]


SPLIT_COLUMNS = ("npxG_p90", "xA_p90", "xGBuildup_p90")


def value_split(row: pd.Series) -> tuple[float, float, float]:
    """(npxG, xA, xGBuildup) as shares of their sum."""
    parts = [float(row[c]) for c in SPLIT_COLUMNS]
    total = sum(parts)
    return tuple(p / total for p in parts) if total > 0 else (0.0, 0.0, 0.0)  # type: ignore[return-value]


def group_split(group: pd.DataFrame) -> tuple[float, float, float]:
    """Split of the average player: mean of each per-90 part, then normalised."""
    return value_split(group[list(SPLIT_COLUMNS)].mean())


def surname(name: str) -> str:
    """'Harry Kane' -> 'Kane'; single names stay as they are."""
    return name.split(" ", 1)[-1]


def possessive(name: str) -> str:
    """'Jan Rotro' -> 'Jan Rotro’s'; names ending in s get a bare apostrophe."""
    return f"{name}’" if name.endswith("s") else f"{name}’s"


def headline(hero: pd.Series, name: str | None = None) -> str:
    """The finding as one sentence, chosen from the hero's value split.

    With ``name`` the sentence names the player ("Most of Jan Rotro’s ...").
    """
    subject = possessive(name) if name else "his"
    npxg, xa, buildup = value_split(hero)
    if buildup >= 0.6:
        return f"Most of {subject} attacking value comes before the final pass."
    if buildup >= 0.5:
        return f"More than half of {subject} attacking value comes before the final pass."
    if buildup >= 0.45:
        return f"Nearly half of {subject} attacking value comes before the final pass."
    if buildup >= 1 / 3:
        return f"More than a third of {subject} attacking value comes before the final pass."
    if npxg >= 0.5:
        return f"Most of {subject} attacking value comes from his own shots."
    if xa >= 0.5:
        return f"Most of {subject} attacking value comes from his final passes."
    return f"Most of {subject} attacking value comes from shots and final passes."


def stats_line(group: pd.DataFrame, hero: pd.Series) -> str:
    """'1.26 involvement per 90 · 7th | 0.87 xGBuildup per 90 · 1st' (ranks in the group)."""
    pid = hero["id"]
    inv_rank = rank_of(group, "involvement_p90", pid)
    build_rank = rank_of(group, "xGBuildup_p90", pid)
    return (f"{hero['involvement_p90']:.2f} involvement per 90 · {ordinal(inv_rank)} | "
            f"{hero['xGBuildup_p90']:.2f} xGBuildup per 90 · {ordinal(build_rank)}")
