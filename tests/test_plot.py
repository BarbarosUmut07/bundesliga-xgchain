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


def test_slide2_has_no_text_problems_and_at_most_six_names() -> None:
    group = _table([f"Player {c}" for c in "ABCDEFGHIJKLMNOP"])
    hero = group.iloc[2]
    meta = plot.Meta(season=2025, matchday=34, as_of=date(2026, 12, 16), min_minutes=900,
                     stage="FINAL")
    fig = plot.render_slide2(group, hero, meta, n_labels=6)
    names = {t.get_text() for t in fig.findobj(Text)} & set(group["player_name"])
    assert plot.text_problems(fig) == []
    assert hero["player_name"] in names and len(names) <= 6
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
    fig2 = plot.render_slide2(group, hero, meta, 6, other)
    for fig in (fig1, fig2):
        names = {t.get_text() for t in fig.findobj(Text)}
        assert other["player_name"] in names and hero["player_name"] in names
        assert plot.text_problems(fig) == []
        plt.close(fig)


def test_season_label() -> None:
    assert plot.season_label(2026) == "2026/27"
    assert plot.season_label(2099) == "2099/00"


def test_notable_only_picks_high_value_outliers() -> None:
    df = pd.DataFrame({"id": [str(i) for i in range(20)],
                       plot.X_COL: [0.1 * i for i in range(20)],
                       plot.Y_COL: [0.5] * 19 + [3.0]})
    picked = plot.notable(df, exclude="19", k=10)
    assert len(picked) > 0
    assert "0" not in set(picked["id"])          # the least involved player
    assert "19" not in set(picked["id"])         # excluded (hero)
    assert (picked[plot.X_COL] >= df[plot.X_COL].quantile(0.85)).all()
