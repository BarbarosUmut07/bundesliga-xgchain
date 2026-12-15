"""The graphic: header, KPI row, bar panel, scatter panel, takeaway and footer.

Every element is positioned in figure coordinates (0-1) taken from a ``Layout``,
so the landscape and portrait versions share all drawing code.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import date
from itertools import combinations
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
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox, blended_transform_factory  # noqa: E402

from src import style  # noqa: E402
from src.insights import HeroError, Kpi, find_player, kpi_captions  # noqa: E402

Rect = tuple[float, float, float, float]  # left, bottom, width, height (figure coords)
SEGMENTS = [("npxG_p90", "npxG", style.NAVY), ("xA_p90", "xA", style.GREY_DARK),
            ("xGBuildup_p90", "xGBuildup", style.GREY_LIGHT)]
HERO_DOT_SIZE = 170
QUADRANTS = [(0.015, 0.975, "left", "top", "FINISHERS"),
             (0.985, 0.975, "right", "top", "COMPLETE ATTACKERS"),
             (0.015, 0.025, "left", "bottom", "QUIET"),
             (0.985, 0.025, "right", "bottom", "BUILDERS")]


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
class Fonts:
    name: float
    subtitle: float
    kpi: float
    kpi_cap: float
    title: float
    panel_sub: float
    row: float
    value: float
    seg: float
    label: float
    quadrant: float
    axis: float
    tick: float
    takeaway: float
    footer: float
    stamp: float


@dataclass(frozen=True)
class Layout:
    """Figure size (px at 1x) and positions of every block (figure coords)."""

    name: str
    size_px: tuple[int, int]
    margin_x: float
    header_y: tuple[float, float]         # name baseline, subtitle baseline
    kpi_y: tuple[float, float]            # number baseline, caption baseline
    kpi_x: tuple[float, ...]              # left edge of each KPI
    dividers_y: tuple[float, ...]         # full-width horizontal rules
    bar_panel: Rect                       # whole bar panel incl. text columns
    bar_axes: Rect                        # bar plotting area
    scatter_panel: Rect
    scatter_axes: Rect
    panel_divider_x: float | None         # vertical rule between panels (landscape)
    title_dy: float                       # panel top -> title baseline
    sub_dy: float                         # panel top -> subtitle baseline
    legend_dy: float                      # subtitle baseline -> legend baseline
    rank_dx: float                        # panel left -> right edge of rank column
    name_dx: float                        # panel left -> left edge of name column
    takeaway_y: float
    footer_y: float
    fonts: Fonts


LANDSCAPE = Layout(
    name="landscape", size_px=(1920, 1080), margin_x=0.04,
    header_y=(0.900, 0.858), kpi_y=(0.745, 0.715), kpi_x=(0.04, 0.355, 0.67),
    dividers_y=(0.825, 0.685, 0.070),
    bar_panel=(0.04, 0.125, 0.445, 0.535), bar_axes=(0.205, 0.140, 0.235, 0.392),
    scatter_panel=(0.53, 0.125, 0.43, 0.535), scatter_axes=(0.57, 0.185, 0.38, 0.37),
    panel_divider_x=0.508, title_dy=0.03, sub_dy=0.062, legend_dy=0.042,
    rank_dx=0.018, name_dx=0.028, takeaway_y=0.095, footer_y=0.035,
    fonts=Fonts(name=44, subtitle=17, kpi=40, kpi_cap=11.5, title=21, panel_sub=13, row=13,
                value=12.5, seg=10, label=11, quadrant=10.5, axis=11.5, tick=10.5,
                takeaway=16, footer=11.5, stamp=90),
)

PORTRAIT = Layout(
    name="4x5", size_px=(1080, 1350), margin_x=0.055,
    header_y=(0.934, 0.904), kpi_y=(0.842, 0.822), kpi_x=(0.055, 0.37, 0.685),
    dividers_y=(0.884, 0.802, 0.392, 0.046),
    bar_panel=(0.055, 0.425, 0.89, 0.362), bar_axes=(0.40, 0.432, 0.455, 0.262),
    scatter_panel=(0.055, 0.07, 0.89, 0.307), scatter_axes=(0.13, 0.105, 0.80, 0.21),
    panel_divider_x=None, title_dy=0.024, sub_dy=0.046, legend_dy=0.027,
    rank_dx=0.03, name_dx=0.045, takeaway_y=0.407, footer_y=0.020,
    fonts=Fonts(name=34, subtitle=13.5, kpi=30, kpi_cap=9, title=17, panel_sub=11, row=11,
                value=10.5, seg=8.5, label=9.5, quadrant=8.5, axis=10, tick=9,
                takeaway=13, footer=9.5, stamp=60),
)
LAYOUTS = {"landscape": LANDSCAPE, "4x5": PORTRAIT}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _text(fig: Figure, x: float, y: float, s: str, size: float, color: str = style.TEXT,
          weight: str = "regular", **kw) -> Text:
    return fig.text(x, y, s, fontsize=size, color=color, fontweight=weight, **kw)


def _text_width(fig: Figure, artist: Text) -> float:
    """Width of a text artist in figure coordinates."""
    bbox = artist.get_window_extent(renderer=fig.canvas.get_renderer())
    return bbox.width / fig.bbox.width


def _hline(fig: Figure, y: float, x0: float, x1: float, lw: float = 0.8) -> None:
    fig.add_artist(plt.Line2D([x0, x1], [y, y], color=style.GREY_LIGHT, lw=lw,
                              transform=fig.transFigure))


def _vline(fig: Figure, x: float, y0: float, y1: float, lw: float = 0.8) -> None:
    fig.add_artist(plt.Line2D([x, x], [y0, y1], color=style.GREY_LIGHT, lw=lw,
                              transform=fig.transFigure))


def split_name(full: str) -> tuple[str, str]:
    """('Jamal', 'Musiala'); single names go entirely to the surname part."""
    parts = full.split(" ", 1)
    return ("", parts[0]) if len(parts) == 1 else (parts[0], parts[1])


def fit_text(fig: Figure, artist: Text, max_width: float) -> None:
    """Shorten a text artist with an ellipsis until it fits ``max_width`` (figure coords)."""
    full = artist.get_text()
    if _text_width(fig, artist) <= max_width:
        return
    for cut in range(len(full) - 1, 0, -1):
        artist.set_text(full[:cut].rstrip(" -.") + "…")
        if _text_width(fig, artist) <= max_width:
            return


def shrink_to_fit(fig: Figure, artist: Text, max_width: float, min_scale: float = 0.7) -> None:
    """Reduce the font size (down to ``min_scale``) until the text fits, then truncate."""
    size = artist.get_fontsize()
    while _text_width(fig, artist) > max_width and artist.get_fontsize() > size * min_scale:
        artist.set_fontsize(artist.get_fontsize() - 0.5)
    fit_text(fig, artist, max_width)


def fmt_value(v: float) -> str:
    return f"{v:.2f}"


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #
def draw_header(fig: Figure, lay: Layout, hero: pd.Series, meta: Meta) -> None:
    first, last = split_name(hero["player_name"])
    x, f = lay.margin_x, lay.fonts
    width = 1 - 2 * lay.margin_x
    first_t = _text(fig, x, lay.header_y[0], first + " " if first else "", f.name, weight="bold")
    last_t = _text(fig, x, lay.header_y[0], last, f.name, meta.accent, weight="bold")
    # long names: shrink both parts together so the line fits the width
    while (_text_width(fig, first_t) + _text_width(fig, last_t) > width
           and last_t.get_fontsize() > f.name * 0.6):
        for t in (first_t, last_t):
            t.set_fontsize(t.get_fontsize() - 1)
    last_t.set_x(x + _text_width(fig, first_t))
    fit_text(fig, last_t, width - _text_width(fig, first_t))
    _text(fig, lay.margin_x, lay.header_y[1],
          f"Bundesliga 2026/27 · Midfielders & forwards with {meta.min_minutes}+ minutes",
          f.subtitle, style.GREY_DARK)


def draw_kpis(fig: Figure, lay: Layout, kpis: list[Kpi], meta: Meta) -> None:
    for x, kpi, cap in zip(lay.kpi_x, kpis, kpi_captions(kpis)):
        _text(fig, x, lay.kpi_y[0], kpi.text, lay.fonts.kpi, meta.accent, weight="bold")
        _text(fig, x, lay.kpi_y[1], cap, lay.fonts.kpi_cap, style.GREY_DARK, weight="semibold")


def _panel_titles(fig: Figure, panel: Rect, title: str, subtitle: str, lay: Layout) -> float:
    """Title + subtitle at the top of a panel; returns the subtitle baseline."""
    x, top = panel[0], panel[1] + panel[3]
    _text(fig, x, top - lay.title_dy, title, lay.fonts.title, weight="bold")
    _text(fig, x, top - lay.sub_dy, subtitle, lay.fonts.panel_sub, style.GREY_DARK)
    return top - lay.sub_dy


def _legend(fig: Figure, x: float, y: float, lay: Layout) -> None:
    w_px, h_px = lay.size_px
    sw, sh = 18 / w_px, 14 / h_px   # swatch size in px -> figure coords
    for _, label, color in SEGMENTS:
        fig.add_artist(Rectangle((x, y - 1 / h_px), sw, sh, color=color,
                                 transform=fig.transFigure))
        t = _text(fig, x + sw + 7 / w_px, y, label, lay.fonts.panel_sub, style.TEXT)
        x += sw + 7 / w_px + _text_width(fig, t) + 24 / w_px


def _segment_label(fig: Figure, ax: Axes, left: float, width: float, y: float,
                   color: str, size: float) -> None:
    """Value inside a segment, only if it fits with padding."""
    t = ax.text(left + width / 2, y, fmt_value(width), ha="center", va="center",
                fontsize=size, fontweight="semibold", zorder=3,
                color=style.TEXT if color == style.GREY_LIGHT else "white")
    seg_px = ax.transData.transform((left + width, 0))[0] - ax.transData.transform((left, 0))[0]
    if t.get_window_extent(fig.canvas.get_renderer()).width + 8 > seg_px:
        t.remove()


def draw_bar_panel(fig: Figure, lay: Layout, table: pd.DataFrame, hero: pd.Series,
                   meta: Meta, takeaway: str) -> None:
    top = table.head(meta.top_n).reset_index(drop=True)
    sub_y = _panel_titles(fig, lay.bar_panel, "Who powers the attack?",
                          f"Top {len(top)} players by xG + xA + xGBuildup per 90.", lay)
    _legend(fig, lay.bar_panel[0], sub_y - lay.legend_dy, lay)

    ax = fig.add_axes(lay.bar_axes)
    ax.set_facecolor("none")
    ax.axis("off")
    ax.set_ylim(len(top) - 0.5, -0.5)
    ax.set_xlim(0, float(top["involvement_p90"].max()))

    row_tf = blended_transform_factory(fig.transFigure, ax.transData)
    px0, pw = lay.bar_panel[0], lay.bar_panel[2]
    col_rank, col_name = px0 + lay.rank_dx, px0 + lay.name_dx
    col_team = lay.bar_axes[0] - 0.008
    col_value = lay.bar_axes[0] + lay.bar_axes[2] + 0.008
    f = lay.fonts
    probe = ax.text(0, 0, "WWW", fontsize=f.row - 1.5, fontweight="semibold")
    code_w = _text_width(fig, probe)   # widest possible team code
    probe.remove()

    for i, row in top.iterrows():
        is_hero = row["id"] == hero["id"]
        if is_hero:
            ax.add_patch(Rectangle((px0, i - 0.5), pw, 1.0, transform=row_tf,
                                   color=meta.accent, alpha=0.09, lw=0, clip_on=False, zorder=0))
        ink = meta.accent if is_hero else style.TEXT
        ax.text(col_rank, i, str(row["rank"]), transform=row_tf, ha="right", va="center",
                fontsize=f.row, color=meta.accent if is_hero else style.GREY_DARK,
                fontweight="semibold" if is_hero else "regular")
        name = ax.text(col_name, i, row["player_name"], transform=row_tf, ha="left",
                       va="center", fontsize=f.row, color=ink,
                       fontweight="bold" if is_hero else "regular")
        fit_text(fig, name, col_team - code_w - 0.012 - col_name)
        ax.text(col_team, i, row["team_code"], transform=row_tf, ha="right", va="center",
                fontsize=f.row - 1.5, color=meta.accent if is_hero else style.GREY_DARK,
                fontweight="semibold")
        left = 0.0
        for col, _, color in SEGMENTS:
            width = float(row[col])
            ax.barh(i, width, left=left, height=0.66, color=color,
                    edgecolor=style.BACKGROUND, linewidth=1.2, zorder=2)
            _segment_label(fig, ax, left, width, i, color, f.seg)
            left += width
        ax.text(col_value, i, fmt_value(row["involvement_p90"]), transform=row_tf,
                ha="left", va="center", fontsize=f.value, fontweight="bold", color=ink)

    t = _text(fig, px0, lay.takeaway_y, takeaway, f.takeaway, meta.accent, weight="semibold")
    shrink_to_fit(fig, t, pw)


def _extreme_players(group: pd.DataFrame, exclude: set[str], k: int) -> pd.DataFrame:
    """k players furthest from the group mean in standardised (x, y) space."""
    z = group[["xGBuildup_p90", "threat_p90"]]
    z = (z - z.mean()) / z.std(ddof=0)
    dist = np.hypot(z.iloc[:, 0], z.iloc[:, 1])
    cand = group.assign(_d=dist)[~group["id"].isin(exclude)]
    return cand.nlargest(k, "_d")


def _resolve_highlights(group: pd.DataFrame, names: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for name in names:
        try:
            rows.append(find_player(group, name))
        except HeroError as exc:
            print(f"Warning: highlight skipped: {exc}")
    return pd.DataFrame(rows, columns=group.columns)


LABEL_BOX = dict(boxstyle="square,pad=0.12", facecolor=style.BACKGROUND, edgecolor="none",
                 alpha=0.85)
HERO_OFFSETS = [(9, 9, "left", "bottom"), (-9, 9, "right", "bottom"), (11, 0, "left", "center"),
                (-11, 0, "right", "center"), (9, -9, "left", "top"), (-9, -9, "right", "top")]


def _hero_label(ax: Axes, hero: pd.Series, group: pd.DataFrame, accent: str,
                size: float) -> Text:
    """Hero label at the candidate position that stays inside the axes and covers fewest dots."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    pts = ax.transData.transform(group[["xGBuildup_p90", "threat_p90"]].to_numpy())
    axbox = ax.get_window_extent(renderer)
    best, best_score = None, None
    for dx, dy, ha, va in HERO_OFFSETS:
        t = ax.annotate(hero["player_name"], (hero["xGBuildup_p90"], hero["threat_p90"]),
                        xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=size, color=accent, fontweight="bold", zorder=6,
                        bbox=LABEL_BOX)
        b = t.get_window_extent(renderer).expanded(1.1, 1.3)
        inside = axbox.x0 <= b.x0 and b.x1 <= axbox.x1 and axbox.y0 <= b.y0 and b.y1 <= axbox.y1
        covered = int(((pts[:, 0] >= b.x0) & (pts[:, 0] <= b.x1)
                       & (pts[:, 1] >= b.y0) & (pts[:, 1] <= b.y1)).sum())
        score = (not inside, covered)
        if best_score is None or score < best_score:
            if best is not None:
                best.remove()
            best, best_score = t, score
        else:
            t.remove()
    return best


def _drop_overlaps(fig: Figure, ranked: list[Text], fixed: list[Text]) -> None:
    """Hide labels (lowest priority last in ``ranked``) that still overlap after adjusting."""
    renderer = fig.canvas.get_renderer()
    kept = [t.get_window_extent(renderer) for t in fixed]
    for t in ranked:
        box = t.get_window_extent(renderer)
        if any(box.overlaps(k) for k in kept):
            t.set_visible(False)
        else:
            kept.append(box)


def _obstacle_points(ax: Axes, boxes: list[Bbox], step_px: float = 6.0
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Grid of data-coordinate points filling display-space boxes, for adjustText to avoid."""
    pts = []
    for b in boxes:
        xs = np.linspace(b.x0, b.x1, max(2, int(b.width / step_px) + 1))
        ys = np.linspace(b.y0, b.y1, max(2, int(b.height / step_px) + 1))
        pts.append(np.array(np.meshgrid(xs, ys)).reshape(2, -1).T)
    data = ax.transData.inverted().transform(np.vstack(pts))
    return data[:, 0], data[:, 1]


def draw_scatter_panel(fig: Figure, lay: Layout, group: pd.DataFrame, hero: pd.Series,
                       meta: Meta) -> None:
    _panel_titles(fig, lay.scatter_panel, "Scoring threat vs. building play",
                  f"All {len(group)} players. Dashed lines show group averages.", lay)
    ax = fig.add_axes(lay.scatter_axes)
    ax.set_facecolor(style.BACKGROUND)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(style.GREY_LIGHT)
    f = lay.fonts
    ax.tick_params(length=0, labelsize=f.tick, colors=style.GREY_DARK, pad=4)
    x, y = group["xGBuildup_p90"], group["threat_p90"]

    ax.scatter(x, y, s=34, color=style.GREY_DARK, alpha=0.5,
                      edgecolor=style.BACKGROUND, linewidth=0.8, zorder=2)
    ax.axvline(x.mean(), color=style.GREY_DARK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.axhline(y.mean(), color=style.GREY_DARK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(0, x.max() * 1.1)
    ax.set_ylim(0, y.max() * 1.12)
    ax.set_xticks(np.arange(0, ax.get_xlim()[1] + 1e-9, 0.1))
    ax.set_yticks(np.arange(0, ax.get_ylim()[1] + 1e-9, 0.2))
    ax.xaxis.set_major_formatter(lambda v, _: "0" if v == 0 else f"{v:.1f}")
    ax.yaxis.set_major_formatter(lambda v, _: "" if v == 0 else f"{v:.1f}")
    ax.set_xlabel("xGBuildup per 90", fontsize=f.axis, color=style.GREY_DARK, labelpad=6)
    ax.set_ylabel("npxG + xA per 90", fontsize=f.axis, color=style.GREY_DARK, labelpad=6)

    captions = [ax.text(cx, cy, label, transform=ax.transAxes, ha=ha, va=va,
                        fontsize=f.quadrant, color=style.GREY_DARK, alpha=0.75,
                        fontweight="semibold", zorder=1)
                for cx, cy, ha, va, label in QUADRANTS]

    highlights = _resolve_highlights(group, meta.highlights)
    exclude = {hero["id"], *highlights["id"]}
    texts: list[Text] = []
    for _, row in _extreme_players(group, exclude, meta.n_labels).iterrows():
        texts.append(ax.text(row["xGBuildup_p90"], row["threat_p90"], row["player_name"],
                             fontsize=f.label, color=style.TEXT, zorder=4, bbox=LABEL_BOX))
    for _, row in highlights.iterrows():
        ax.scatter(row["xGBuildup_p90"], row["threat_p90"], s=60, color=meta.accent,
                   edgecolor=style.BACKGROUND, linewidth=1.2, zorder=4)
        texts.append(ax.text(row["xGBuildup_p90"], row["threat_p90"], row["player_name"],
                             fontsize=f.label, color=meta.accent, fontweight="semibold",
                             zorder=4, bbox=LABEL_BOX))
    ax.scatter(hero["xGBuildup_p90"], hero["threat_p90"], s=HERO_DOT_SIZE, color=meta.accent,
                          edgecolor=style.BACKGROUND, linewidth=2, zorder=5)
    fig.canvas.draw()
    hero_text = _hero_label(ax, hero, group, meta.accent, f.label + 2)
    renderer = fig.canvas.get_renderer()
    obstacles = [t.get_window_extent(renderer) for t in (*captions, hero_text)]
    cx, cy = ax.transData.transform((hero["xGBuildup_p90"], hero["threat_p90"]))
    r_px = np.sqrt(HERO_DOT_SIZE) / 2 * fig.dpi / 72 * 1.4   # marker size is in pt^2
    obstacles.append(Bbox([[cx - r_px, cy - r_px], [cx + r_px, cy + r_px]]))
    ox, oy = _obstacle_points(ax, obstacles)
    _, leaders = adjust_text(texts, ax=ax, x=np.r_[x.to_numpy(), ox], y=np.r_[y.to_numpy(), oy],
                expand=(1.15, 1.35),
                force_static=(0.3, 0.5), force_text=(0.3, 0.5), iter_lim=1000,
                arrowprops=dict(arrowstyle="-", color=style.GREY_DARK, lw=0.6))
    # highlights outrank extreme labels; extremes are already sorted by distance
    n_ext = len(texts) - len(highlights)
    _drop_overlaps(fig, texts[n_ext:] + texts[:n_ext], [hero_text, *captions])
    for line in leaders:  # hide leader lines of dropped labels
        patch = getattr(line, "arrow_patch", line)
        owner = getattr(patch, "patchA", None)
        if owner is not None and not owner.get_visible():
            line.set_visible(False)


def draw_footer(fig: Figure, lay: Layout, meta: Meta) -> None:
    md = f"Matchday {meta.matchday} " if meta.matchday else ""
    source = "SYNTHETIC SAMPLE DATA" if meta.sample else "Understat"
    _text(fig, lay.margin_x, lay.footer_y, f"Data: {source} · {md}(as of {meta.as_of:%d.%m.%Y})",
          lay.fonts.footer, style.GREY_DARK)
    _text(fig, 1 - lay.margin_x, lay.footer_y, meta.handle, lay.fonts.footer, style.TEXT,
          weight="semibold", ha="right")


def draw_sample_stamp(fig: Figure, lay: Layout) -> None:
    t = fig.text(0.5, 0.5, "SAMPLE DATA · NOT REAL", fontsize=lay.fonts.stamp,
                 color=style.GREY_LIGHT, alpha=0.35, fontweight="bold", rotation=20,
                 ha="center", va="center", zorder=10)
    t.set_gid("sample-stamp")


def draw_dividers(fig: Figure, lay: Layout) -> None:
    for y in lay.dividers_y:
        _hline(fig, y, lay.margin_x, 1 - lay.margin_x)
    if lay.panel_divider_x is not None:
        p = lay.bar_panel
        _vline(fig, lay.panel_divider_x, p[1] - 0.04, p[1] + p[3])


# --------------------------------------------------------------------------- #
# Quality check: overlapping or clipped text
# --------------------------------------------------------------------------- #
def text_problems(fig: Figure, pad_px: float = 1.0) -> list[str]:
    """Pairs of visible texts whose boxes overlap, and texts outside the figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes: list[tuple[str, Bbox]] = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip() or t.get_gid() == "sample-stamp":
            continue
        boxes.append((t.get_text(), t.get_window_extent(renderer).expanded(1, 1)))
    problems = [f"clipped: {s!r}" for s, b in boxes
                if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height]
    for (s1, b1), (s2, b2) in combinations(boxes, 2):
        if (min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > pad_px
                and min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > pad_px):
            problems.append(f"overlap: {s1!r} <> {s2!r}")
    return problems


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
        draw_sample_stamp(fig, lay)
    return fig


def slug(name: str) -> str:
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
