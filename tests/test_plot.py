"""Layout checks for slide 1 on a minimal inline table (rendered in memory only)."""
from __future__ import annotations

from datetime import date

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.text import Text

from src import insights, plot, process


def _table(names: list[str]) -> pd.DataFrame:
    rows = [{"id": str(i), "player_name": n, "position": "M", "time": 900,
             "team_title": "Borussia M.Gladbach", "npxG": 1.0 + i % 3, "xA": 1.0 + i % 2,
             "xGBuildup": 2.0 + i % 4, "xGChain": 5.0, "xG": 1.0}
            for i, n in enumerate(names)]
    return process.build_table(pd.DataFrame(rows), 600, "attacking")


def _render(names: list[str]) -> list[str]:
    group = _table(names)
    hero = group.iloc[3]
    meta = plot.Meta(season=2026, matchday=14, as_of=date(2026, 12, 15), min_minutes=600)
    fig = plot.render_slide1(group, hero, insights.headline(hero, hero["player_name"]),
                             insights.stats_line(group, hero), meta)
    problems = plot.text_problems(fig)
    plt.close(fig)
    return problems


def test_slide1_has_no_text_problems() -> None:
    assert _render([f"Player {c}" for c in "ABCDEFGHIJKL"]) == []


def test_slide1_handles_very_long_and_short_names() -> None:
    names = ["Bo", "Maximilian Alexander Konstantin Wolfeschlegelsteinhausen-Bergerdorff",
             "X", "Konstantinos Mavropanos-Papadopoulos Junior"] + [f"P {i}" for i in range(8)]
    assert _render(names) == []


def test_slide2_has_no_text_problems_and_five_names_without_compare() -> None:
    group = _table([f"Player {c}" for c in "ABCDEFGHIJKLMNOP"])
    hero = group.iloc[2]
    meta = plot.Meta(season=2025, matchday=34, as_of=date(2026, 12, 16), min_minutes=900,
                     stage="FINAL")
    fig = plot.render_slide2(group, hero, meta, per_axis=2)
    names = {t.get_text() for t in fig.findobj(Text)} & set(group["player_name"])
    assert plot.text_problems(fig) == []
    assert hero["player_name"] in names and len(names) == 5
    plt.close(fig)


def test_hero_outside_top_n_gets_its_own_row() -> None:
    group = _table([f"Player {c}" for c in "ABCDEFGHIJKLMNOP"])
    hero = group.iloc[13]                       # ranked 14th, outside the top 10
    meta = plot.Meta(season=2025, matchday=34, as_of=date(2026, 12, 16), min_minutes=900)
    fig = plot.render_slide1(group, hero, "Headline.", "Numbers.", meta)
    texts = [t.get_text() for t in fig.findobj(Text)]
    assert hero["player_name"] in texts and str(hero["rank"]) in texts
    assert plot.text_problems(fig) == []
    plt.close(fig)


def test_compare_player_is_shown_on_both_slides() -> None:
    group = _table([f"Player {c}" for c in "ABCDEFGHIJKLMNOP"])
    hero, other = group.iloc[2], group.iloc[12]      # compare ranked 13th: extra row
    meta = plot.Meta(season=2025, matchday=34, as_of=date(2026, 12, 16), min_minutes=900)
    fig1 = plot.render_slide1(group, hero, "Headline.", "Numbers.", meta, other, "Other: x")
    fig2 = plot.render_slide2(group, hero, meta, 2, other)
    for fig in (fig1, fig2):
        names = {t.get_text() for t in fig.findobj(Text)}
        assert other["player_name"] in names and hero["player_name"] in names
        assert plot.text_problems(fig) == []
        plt.close(fig)


def test_season_label() -> None:
    assert plot.season_label(2026) == "2026/27"
    assert plot.season_label(2099) == "2099/00"


def test_label_picks_top_two_per_axis_without_hero_or_compare() -> None:
    df = pd.DataFrame({"id": [str(i) for i in range(10)],
                       plot.X_COL: [0.1 * i for i in range(10)],          # 9 is top scorer
                       plot.Y_COL: [1.0 - 0.1 * i for i in range(10)]})   # 0 is top builder
    picked = list(plot.label_picks(df, skip={"0", "9"}, per_axis=2)["id"])
    assert picked == ["1", "2", "8", "7"]


def test_label_picks_never_repeat_a_player() -> None:
    df = pd.DataFrame({"id": list("abcd"), plot.X_COL: [4, 3, 2, 1],
                       plot.Y_COL: [4, 3, 2, 1]})
    picked = list(plot.label_picks(df, skip=set(), per_axis=2)["id"])
    assert picked == ["a", "b", "c", "d"]
