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
    label: str         # small-caps label without the rank
    rank: int
    n: int

    @property
    def caption(self) -> str:
        return f"{self.label} · {ordinal(self.rank)}"


def ordinal(n: int) -> str:
    """1 -> '1st', 2 -> '2nd', 11 -> '11th', 23 -> '23rd'."""
    if n < 0:
        raise ValueError("ordinal() needs a non-negative integer")
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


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
    raise HeroError(f"{name!r} is ambiguous: {', '.join(hits['player_name'].head(5))}")


def select_hero(group: pd.DataFrame, name: str | None, everyone: pd.DataFrame | None = None,
                min_minutes: int | None = None) -> pd.Series:
    """Hero row from the ranked group; default is the player ranked 1st.

    If the name exists in ``everyone`` but not in ``group``, explain why.
    """
    if not name:
        return group.iloc[0]
    try:
        return find_player(group, name)
    except HeroError:
        if everyone is None:
            raise
        try:
            row = find_player(everyone, name)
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


def hero_kpis(group: pd.DataFrame, hero: pd.Series) -> list[Kpi]:
    """The three KPIs of the header row."""
    n, pid = len(group), hero["id"]
    inv_rank = rank_of(group, "involvement_p90", pid)
    return [
        Kpi(hero["involvement_p90"], f"{hero['involvement_p90']:.2f}",
            "xG + xA + BUILDUP PER 90", inv_rank, n),
        Kpi(hero["xGBuildup_p90"], f"{hero['xGBuildup_p90']:.2f}",
            "xGBUILDUP PER 90", rank_of(group, "xGBuildup_p90", pid), n),
        Kpi(hero["buildup_share"], f"{hero['buildup_share']:.0%}",
            "SHARE FROM BUILDUP", rank_of(group, "buildup_share", pid), n),
    ]


def kpi_captions(kpis: list[Kpi]) -> list[str]:
    """Captions as on the graphic; the first one also states the group size."""
    first = f"{kpis[0].caption} OF {kpis[0].n}"
    return [first] + [k.caption for k in kpis[1:]]


def takeaway(hero: pd.Series, group: pd.DataFrame) -> str:
    """One sentence about where the hero's involvement comes from."""
    share = float(hero["buildup_share"])
    pct = f"{share:.0%}"
    if share >= 0.55:
        return f"More than half of his involvement ({pct}) comes before the final pass."
    if share >= 0.45:
        return f"Nearly half of his involvement ({pct}) comes before the final pass."
    if share >= 1 / 3:
        return f"More than a third of his involvement ({pct}) comes before the final pass."
    threat_rank = rank_of(group, "threat_p90", hero["id"])
    return (f"{1 - share:.0%} of his involvement comes from his own shots and final passes "
            f"({ordinal(threat_rank)} for npxG + xA per 90).")
