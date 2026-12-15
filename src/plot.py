"""The graphic: header, KPI row, bar panel, scatter panel, takeaway and footer.

Every element is positioned in figure coordinates (0-1) taken from a ``Layout``,
so the landscape and portrait versions share all drawing code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from adjustText import adjust_text  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from src import style  # noqa: E402
from src.insights import Kpi, kpi_captions  # noqa: E402

Rect = tuple[float, float, float, float]  # left, bottom, width, height (figure coords)
SEGMENTS = [("npxG_p90", "npxG", style.NAVY), ("xA_p90", "xA", style.GREY_DARK),
            ("xGBuildup_p90", "xGBuildup", style.GREY_LIGHT)]


@dataclass(frozen=True)
class Meta:
    """Non-statistical inputs: labels, colours, footer data."""

    matchday: int | None
    as_of: date
    min_minutes: int
    accent: str = style.DEFAULT_ACCENT
    handle: str = "@BarbarosUmut07"
    highlights: tuple[str, ...] = ()
    top_n: int = 15
    n_labels: int = 9
    sample: bool = False


@dataclass(frozen=True)
class Layout:
    """Figure size (px at 1x) and positions of every block."""

    name: str
    size_px: tuple[int, int]
    margin_x: float
    header_y: tuple[float, float]         # name baseline, subtitle baseline
    kpi_y: tuple[float, float]            # number baseline, caption baseline
    kpi_x: tuple[float, ...]              # left edge of each KPI
    dividers_y: tuple[float, ...]         # full-width horizontal rules
    bar_panel: Rect                       # whole left panel (incl. text columns)
    bar_axes: Rect                        # the bar plotting area
    scatter_panel: Rect
    scatter_axes: Rect
    panel_divider_x: float | None         # vertical rule between panels (landscape)
    takeaway_y: float
    footer_y: float
    font: dict[str, float] = field(default_factory=dict)


LANDSCAPE = Layout(
    name="landscape", size_px=(1920, 1080), margin_x=0.04,
    header_y=(0.900, 0.858), kpi_y=(0.745, 0.715), kpi_x=(0.04, 0.355, 0.67),
    dividers_y=(0.825, 0.685, 0.070),
    bar_panel=(0.04, 0.125, 0.445, 0.535), bar_axes=(0.205, 0.140, 0.235, 0.392),
    scatter_panel=(0.53, 0.125, 0.43, 0.535), scatter_axes=(0.565, 0.175, 0.385, 0.385),
    panel_divider_x=0.508, takeaway_y=0.095, footer_y=0.035,
    font={"name": 44, "subtitle": 17, "kpi": 40, "kpi_cap": 11.5, "title": 21,
          "panel_sub": 13, "row": 13, "value": 12.5, "seg": 10, "label": 11,
          "quadrant": 12, "axis": 11.5, "takeaway": 16, "footer": 11.5},
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _text(fig: Figure, x: float, y: float, s: str, size: float, color: str = style.TEXT,
          weight: str = "regular", **kw) -> plt.Text:
    return fig.text(x, y, s, fontsize=size, color=color, fontweight=weight, **kw)


def _text_width(fig: Figure, artist: plt.Text) -> float:
    """Width of a text artist in figure coordinates."""
    bbox = artist.get_window_extent(renderer=fig.canvas.get_renderer())
    return bbox.width / fig.bbox.width


def _hline(fig: Figure, y: float, x0: float, x1: float, lw: float = 0.8) -> None:
    fig.add_artist(plt.Line2D([x0, x1], [y, y], color=style.GREY_LIGHT, lw=lw,
                              transform=fig.transFigure))


def _vline(fig: Figure, x: float, y0: float, y1: float, lw: float = 0.8) -> None:
    fig.add_artist(plt.Line2D([x, x], [y0, y1], color=style.GREY_LIGHT, lw=lw,
                              transform=fig.transFigure))


def _clean_axes(ax: Axes) -> None:
    ax.set_facecolor(style.BACKGROUND)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(style.GREY_LIGHT)
    ax.tick_params(length=0, labelsize=10, colors=style.GREY_DARK)


def split_name(full: str) -> tuple[str, str]:
    """('Jamal', 'Musiala'); single names go entirely to the surname part."""
    parts = full.split(" ", 1)
    return ("", parts[0]) if len(parts) == 1 else (parts[0], parts[1])


def fit_text(fig: Figure, artist: plt.Text, max_width: float) -> None:
    """Shorten a text artist with an ellipsis until it fits ``max_width`` (figure coords)."""
    full = artist.get_text()
    if _text_width(fig, artist) <= max_width:
        return
    for cut in range(len(full) - 1, 0, -1):
        artist.set_text(full[:cut].rstrip(" -.") + "…")
        if _text_width(fig, artist) <= max_width:
            return


def fmt_value(v: float) -> str:
    return f"{v:.2f}"


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #
def draw_header(fig: Figure, lay: Layout, hero: pd.Series, meta: Meta) -> None:
    first, last = split_name(hero["player_name"])
    x, f = lay.margin_x, lay.font
    if first:
        t = _text(fig, x, lay.header_y[0], first + " ", f["name"], weight="bold")
        x += _text_width(fig, t)
    _text(fig, x, lay.header_y[0], last, f["name"], meta.accent, weight="bold")
    _text(fig, lay.margin_x, lay.header_y[1],
          f"Bundesliga 2026/27 · Midfielders & forwards with {meta.min_minutes}+ minutes",
          f["subtitle"], style.GREY_DARK)


def draw_kpis(fig: Figure, lay: Layout, kpis: list[Kpi], meta: Meta) -> None:
    for x, kpi, cap in zip(lay.kpi_x, kpis, kpi_captions(kpis)):
        _text(fig, x, lay.kpi_y[0], kpi.text, lay.font["kpi"], meta.accent, weight="bold")
        _text(fig, x, lay.kpi_y[1], cap, lay.font["kpi_cap"], style.GREY_DARK, weight="semibold")


def _panel_titles(fig: Figure, panel: Rect, title: str, subtitle: str, lay: Layout) -> float:
    """Title + subtitle at the top of a panel; returns y just below the subtitle."""
    x, top = panel[0], panel[1] + panel[3]
    _text(fig, x, top - 0.03, title, lay.font["title"], weight="bold")
    _text(fig, x, top - 0.062, subtitle, lay.font["panel_sub"], style.GREY_DARK)
    return top - 0.062


def _legend(fig: Figure, x: float, y: float, lay: Layout) -> None:
    for _, label, color in SEGMENTS:
        fig.add_artist(Rectangle((x, y - 0.002), 0.011, 0.018, color=color,
                                 transform=fig.transFigure))
        t = _text(fig, x + 0.015, y, label, lay.font["panel_sub"], style.TEXT)
        x += 0.015 + _text_width(fig, t) + 0.02


def _segment_label(fig: Figure, ax: Axes, left: float, width: float, y: float,
                   value: float, color: str, size: float) -> None:
    """Value inside a segment, only if it fits with padding."""
    t = ax.text(left + width / 2, y, fmt_value(value), ha="center", va="center",
                fontsize=size, fontweight="semibold",
                color=style.TEXT if color == style.GREY_LIGHT else "white")
    renderer = fig.canvas.get_renderer()
    seg_px = ax.transData.transform((left + width, 0))[0] - ax.transData.transform((left, 0))[0]
    if t.get_window_extent(renderer).width + 8 > seg_px:
        t.remove()


def draw_bar_panel(fig: Figure, lay: Layout, table: pd.DataFrame, hero: pd.Series,
                   meta: Meta, takeaway: str) -> None:
    top = table.head(meta.top_n).reset_index(drop=True)
    sub_y = _panel_titles(fig, lay.bar_panel, "Who powers the attack?",
                          f"Top {len(top)} players by xG + xA + xGBuildup per 90.", lay)
    _legend(fig, lay.bar_panel[0], sub_y - 0.04, lay)

    ax = fig.add_axes(lay.bar_axes)
    ax.set_facecolor("none")
    ax.axis("off")
    n = len(top)
    ax.set_ylim(n - 0.5, -0.5)
    xmax = float(top["involvement_p90"].max())
    ax.set_xlim(0, xmax * 1.0)

    row_tf = blended_transform_factory(fig.transFigure, ax.transData)
    px0, pw = lay.bar_panel[0], lay.bar_panel[2]
    col_rank, col_name = px0 + 0.018, px0 + 0.028
    col_team = lay.bar_axes[0] - 0.008
    col_value = lay.bar_axes[0] + lay.bar_axes[2] + 0.008
    f = lay.font

    for i, row in top.iterrows():
        is_hero = row["id"] == hero["id"]
        if is_hero:
            ax.add_patch(Rectangle((px0, i - 0.5), pw, 1.0, transform=row_tf,
                                   color=meta.accent, alpha=0.09, lw=0, clip_on=False, zorder=0))
        name_color = meta.accent if is_hero else style.TEXT
        weight = "bold" if is_hero else "regular"
        ax.text(col_rank, i, str(row["rank"]), transform=row_tf, ha="right", va="center",
                fontsize=f["row"], color=style.GREY_DARK)
        name = ax.text(col_name, i, row["player_name"], transform=row_tf, ha="left",
                       va="center", fontsize=f["row"], color=name_color, fontweight=weight)
        fit_text(fig, name, col_team - col_name - 0.032)
        ax.text(col_team, i, row["team_code"], transform=row_tf, ha="right", va="center",
                fontsize=f["row"] - 1.5, color=meta.accent if is_hero else style.GREY_DARK,
                fontweight="semibold")
        left = 0.0
        for col, _, color in SEGMENTS:
            width = float(row[col])
            ax.barh(i, width, left=left, height=0.68, color=color,
                    edgecolor=style.BACKGROUND, linewidth=1.2, zorder=2)
            _segment_label(fig, ax, left, width, i, width, color, f["seg"])
            left += width
        ax.text(col_value, i, fmt_value(row["involvement_p90"]), transform=row_tf,
                ha="left", va="center", fontsize=f["value"], fontweight="bold",
                color=name_color)

    _text(fig, px0, lay.takeaway_y, takeaway, f["takeaway"], meta.accent, weight="semibold")


def _extreme_players(group: pd.DataFrame, exclude: set[str], k: int) -> pd.DataFrame:
    """k players furthest from the group mean in standardised (x, y) space."""
    z = group[["xGBuildup_p90", "threat_p90"]]
    z = (z - z.mean()) / z.std(ddof=0)
    dist = np.hypot(z.iloc[:, 0], z.iloc[:, 1])
    cand = group.assign(_d=dist)[~group["id"].isin(exclude)]
    return cand.nlargest(k, "_d")


def _resolve_highlights(group: pd.DataFrame, names: tuple[str, ...]) -> pd.DataFrame:
    from src.insights import HeroError, find_player

    rows = []
    for name in names:
        try:
            rows.append(find_player(group, name))
        except HeroError as exc:
            print(f"Warning: highlight skipped: {exc}")
    return pd.DataFrame(rows)


def draw_scatter_panel(fig: Figure, lay: Layout, group: pd.DataFrame, hero: pd.Series,
                       meta: Meta) -> None:
    _panel_titles(fig, lay.scatter_panel, "Scoring threat vs. building play",
                  f"All {len(group)} players. Dashed lines show group averages.", lay)
    ax = fig.add_axes(lay.scatter_axes)
    _clean_axes(ax)
    f = lay.font
    x, y = group["xGBuildup_p90"], group["threat_p90"]

    ax.scatter(x, y, s=34, color=style.GREY_DARK, alpha=0.55, edgecolor=style.BACKGROUND,
               linewidth=0.8, zorder=2)
    ax.axvline(x.mean(), color=style.GREY_DARK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.axhline(y.mean(), color=style.GREY_DARK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(0, x.max() * 1.08)
    ax.set_ylim(0, y.max() * 1.08)
    ax.set_xlabel("xGBuildup per 90", fontsize=f["axis"], color=style.GREY_DARK)
    ax.set_ylabel("npxG + xA per 90", fontsize=f["axis"], color=style.GREY_DARK)

    corners = [(0.01, 0.98, "left", "top", "Finishers"),
               (0.99, 0.98, "right", "top", "Complete attackers"),
               (0.01, 0.02, "left", "bottom", "Quiet"),
               (0.99, 0.02, "right", "bottom", "Builders")]
    for cx, cy, ha, va, label in corners:
        ax.text(cx, cy, label, transform=ax.transAxes, ha=ha, va=va,
                fontsize=f["quadrant"], color=style.GREY_DARK, alpha=0.8, fontstyle="italic")

    highlights = _resolve_highlights(group, meta.highlights)
    texts = []
    exclude = {hero["id"], *highlights.get("id", pd.Series(dtype=str))}
    for _, row in _extreme_players(group, exclude, meta.n_labels).iterrows():
        texts.append(ax.text(row["xGBuildup_p90"], row["threat_p90"], row["player_name"],
                             fontsize=f["label"], color=style.TEXT))
    for _, row in highlights.iterrows():
        ax.scatter(row["xGBuildup_p90"], row["threat_p90"], s=60, color=meta.accent,
                   edgecolor=style.BACKGROUND, linewidth=1.2, zorder=4)
        texts.append(ax.text(row["xGBuildup_p90"], row["threat_p90"], row["player_name"],
                             fontsize=f["label"], color=meta.accent, fontweight="semibold"))
    ax.scatter(hero["xGBuildup_p90"], hero["threat_p90"], s=170, color=meta.accent,
               edgecolor=style.BACKGROUND, linewidth=2, zorder=5)
    texts.append(ax.text(hero["xGBuildup_p90"], hero["threat_p90"], hero["player_name"],
                         fontsize=f["label"] + 2, color=meta.accent, fontweight="bold"))
    adjust_text(texts, ax=ax, x=x.to_numpy(), y=y.to_numpy(),
                arrowprops=dict(arrowstyle="-", color=style.GREY_DARK, lw=0.6))


def draw_footer(fig: Figure, lay: Layout, meta: Meta) -> None:
    md = f"Matchday {meta.matchday} " if meta.matchday else ""
    source = "SYNTHETIC SAMPLE DATA" if meta.sample else "Understat"
    _text(fig, lay.margin_x, lay.footer_y, f"Data: {source} · {md}(as of {meta.as_of:%d.%m.%Y})",
          lay.font["footer"], style.GREY_DARK)
    _text(fig, 1 - lay.margin_x, lay.footer_y, meta.handle, lay.font["footer"], style.TEXT,
          weight="semibold", ha="right")


def draw_sample_stamp(fig: Figure) -> None:
    fig.text(0.5, 0.5, "SAMPLE DATA · NOT REAL", fontsize=90, color=style.GREY_LIGHT,
             alpha=0.35, fontweight="bold", rotation=20, ha="center", va="center", zorder=10)


def draw_dividers(fig: Figure, lay: Layout) -> None:
    for y in lay.dividers_y:
        _hline(fig, y, lay.margin_x, 1 - lay.margin_x)
    if lay.panel_divider_x is not None:
        p = lay.bar_panel
        _vline(fig, lay.panel_divider_x, p[1] - 0.04, p[1] + p[3])


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def render(group: pd.DataFrame, hero: pd.Series, kpis: list[Kpi], takeaway: str,
           meta: Meta, lay: Layout = LANDSCAPE) -> Figure:
    style.apply_style()
    w, h = lay.size_px
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    draw_dividers(fig, lay)
    draw_header(fig, lay, hero, meta)
    draw_kpis(fig, lay, kpis, meta)
    draw_bar_panel(fig, lay, group, hero, meta, takeaway)
    draw_scatter_panel(fig, lay, group, hero, meta)
    draw_footer(fig, lay, meta)
    if meta.sample:
        draw_sample_stamp(fig)
    return fig


def slug(name: str) -> str:
    import unicodedata

    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return "-".join(ascii_name.lower().split())


def save(fig: Figure, out_dir: Path, hero_name: str, layout: str, sample: bool) -> list[Path]:
    """PNG at 2x pixel density plus SVG. Returns the written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"xgchain_{slug(hero_name)}_{layout}{'_SAMPLE' if sample else ''}"
    png, svg = out_dir / f"{stem}.png", out_dir / f"{stem}.svg"
    fig.savefig(png, dpi=200)
    fig.savefig(svg)
    plt.close(fig)
    return [png, svg]
