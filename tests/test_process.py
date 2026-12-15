"""Tests for per-90 maths, filtering, ranking, KPIs and ordinal formatting."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from src import fetch, insights, process
from src.sample import make_sample_league


def _df(rows: list[dict]) -> pd.DataFrame:
    base = {"id": "0", "team_title": "Bayern Munich", "position": "F S", "time": 900,
            "npxG": 0.0, "xA": 0.0, "xGBuildup": 0.0, "xGChain": 0.0, "xG": 0.0}
    return pd.DataFrame([base | {"id": str(i), "player_name": f"P{i}"} | r
                         for i, r in enumerate(rows)])


# --- per 90 ---------------------------------------------------------------- #
def test_per90_basic_and_zero_minutes() -> None:
    out = process.per90(pd.Series([3.0, 1.0]), pd.Series([270, 0]))
    assert out.iloc[0] == pytest.approx(1.0)
    assert math.isnan(out.iloc[1])


def test_add_metrics_involvement_and_share() -> None:
    df = process.add_metrics(_df([{"time": 450, "npxG": 1.0, "xA": 0.5, "xGBuildup": 1.5}]))
    row = df.iloc[0]
    assert row["npxG_p90"] == pytest.approx(0.2)
    assert row["involvement_p90"] == pytest.approx(0.6)
    assert row["buildup_share"] == pytest.approx(0.5)
    assert row["team_code"] == "FCB"


def test_buildup_share_nan_when_no_involvement() -> None:
    assert math.isnan(process.add_metrics(_df([{}])).iloc[0]["buildup_share"])


# --- filter ---------------------------------------------------------------- #
@pytest.mark.parametrize(("pos", "attacking", "outfield"), [
    ("F S", True, True), ("M S", True, True), ("D M S", True, True),
    ("D S", False, True), ("GK", False, False), ("FW", False, True),
])
def test_position_mask(pos: str, attacking: bool, outfield: bool) -> None:
    s = pd.Series([pos])
    assert bool(process.position_mask(s, "attacking").iloc[0]) is attacking
    assert bool(process.position_mask(s, "outfield").iloc[0]) is outfield


def test_filter_minutes_threshold_is_inclusive() -> None:
    df = _df([{"time": 599}, {"time": 600}, {"time": 1200, "position": "D S"}])
    kept = process.filter_players(df, 600, "attacking")
    assert kept["time"].tolist() == [600]


def test_invalid_position_mode() -> None:
    with pytest.raises(ValueError):
        process.position_mask(pd.Series(["F"]), "strikers")


# --- ranking --------------------------------------------------------------- #
def test_rank_players_order_and_ties() -> None:
    df = process.add_metrics(_df([
        {"player_name": "Zed", "npxG": 1.0}, {"player_name": "Amy", "npxG": 1.0},
        {"player_name": "Bob", "npxG": 2.0},
    ]))
    ranked = process.rank_players(df)
    assert ranked["player_name"].tolist() == ["Bob", "Amy", "Zed"]
    assert ranked["rank"].tolist() == [1, 2, 2]


def test_team_code_fallback() -> None:
    assert process.team_code("Borussia Dortmund") == "BVB"
    assert process.team_code("Elversberg") == "SVE"
    assert process.team_code("Some New Club") == "SOM"


# --- ordinal --------------------------------------------------------------- #
@pytest.mark.parametrize(("n", "expected"), [
    (1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (11, "11th"), (12, "12th"),
    (13, "13th"), (21, "21st"), (22, "22nd"), (101, "101st"), (111, "111th"), (0, "0th"),
])
def test_ordinal(n: int, expected: str) -> None:
    assert insights.ordinal(n) == expected


# --- insights on the (fake) sample league ---------------------------------- #
@pytest.fixture(scope="module")
def sample_group() -> tuple[pd.DataFrame, pd.DataFrame]:
    players = fetch.players_frame(make_sample_league())
    return process.add_metrics(players), process.build_table(players, 600, "attacking")


def test_default_hero_is_rank_one(sample_group) -> None:
    _, group = sample_group
    hero = insights.select_hero(group, None)
    kpis = insights.hero_kpis(group, hero)
    assert kpis[0].rank == 1 and kpis[0].n == len(group)
    assert kpis[0].pct == pytest.approx(1.0)
    assert all(0.0 <= k.pct <= 1.0 for k in kpis)


def test_hero_below_threshold_gives_clear_error(sample_group) -> None:
    everyone, group = sample_group
    low = everyone[(everyone["time"] < 600) & (everyone["time"] > 0)
                   & process.position_mask(everyone["position"], "attacking")]
    name = next(n for n in low["player_name"] if (everyone["player_name"] == n).sum() == 1)
    with pytest.raises(insights.HeroError, match="below the 600-minute threshold"):
        insights.select_hero(group, name, everyone, 600)


def test_hero_lookup_is_accent_and_case_insensitive() -> None:
    df = pd.DataFrame({"player_name": ["Thomas Müller", "Jamal Musiala"]})
    assert insights.find_player(df, "thomas muller")["player_name"] == "Thomas Müller"
    assert insights.find_player(df, "Musiala")["player_name"] == "Jamal Musiala"
    with pytest.raises(insights.HeroError):
        insights.find_player(df, "mu")  # ambiguous substring


def test_percentile_ends() -> None:
    df = pd.DataFrame({"id": ["a", "b", "c"], "v": [3.0, 2.0, 1.0]})
    assert insights.percentile(df, "v", "a") == pytest.approx(1.0)
    assert insights.percentile(df, "v", "b") == pytest.approx(0.5)
    assert insights.percentile(df, "v", "c") == pytest.approx(0.0)


def test_value_split_sums_to_one(sample_group) -> None:
    _, group = sample_group
    assert sum(insights.value_split(group.iloc[0])) == pytest.approx(1.0)
    assert sum(insights.group_split(group)) == pytest.approx(1.0)


@pytest.mark.parametrize(("parts", "start"), [
    ((0.1, 0.1, 0.8), "Most of his attacking value comes before"),
    ((0.2, 0.25, 0.55), "More than half"),
    ((0.3, 0.23, 0.47), "Nearly half"),
    ((0.4, 0.2, 0.4), "More than a third"),
    ((0.7, 0.1, 0.2), "Most of his attacking value comes from his own shots"),
    ((0.1, 0.6, 0.3), "Most of his attacking value comes from his final passes"),
    ((0.4, 0.35, 0.25), "Most of his attacking value comes from shots and final passes"),
])
def test_headline_buckets(parts: tuple[float, float, float], start: str) -> None:
    hero = pd.Series(dict(zip(insights.SPLIT_COLUMNS, parts)))
    assert insights.headline(hero).startswith(start)
