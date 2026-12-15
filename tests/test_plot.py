"""Layout checks for slide 1 on a minimal inline table (rendered in memory only)."""
from __future__ import annotations

from datetime import date

import matplotlib.pyplot as plt
import pandas as pd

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


def test_season_label() -> None:
    assert plot.season_label(2026) == "2026/27"
    assert plot.season_label(2099) == "2099/00"
