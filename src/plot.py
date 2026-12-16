"""Carousel slides in a light, calm style.

Slide 1 (4:5) is the ranking: overline, headline, the hero's numbers in one
line, the top 10 as stacked rounded bars, and a footer. All drawing happens on
a full-figure canvas axes whose units are pixels (1 unit = 1 px at 1080 px
width, y pointing down), so rounded shapes stay round and sizes are exact.
"""
from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

from src import style  # noqa: E402

SIZE_4X5 = (1080, 1350)
MARGIN = 72
SEGMENTS = [("npxG_p90", "npxG", style.NPXG), ("xA_p90", "xA", style.XA),
            ("xGBuildup_p90", "xGBuildup", style.BUILDUP)]


@dataclass(frozen=True)
class Meta:
    """Non-statistical inputs: labels and footer data."""

    season: int
    matchday: int | None
    as_of: date
    min_minutes: int
    credit: str = "Understat"
    stage: str | None = None   # e.g. "FINAL"; replaces "MATCHDAY n" in the overline
    handle: str = "@BarbarosUmut07"
    top_n: int = 10


@dataclass(frozen=True)
class Fonts:
    """Font sizes in px at 1080 px width. Body >= 28 px, labels >= 24 px."""

    overline: float = 24
    headline: float = 54
    numbers: float = 32
    body: float = 28
    label: float = 24


F = Fonts()


# --------------------------------------------------------------------------- #
# Canvas: pixel-unit drawing helpers
# --------------------------------------------------------------------------- #
class Canvas:
    """Full-figure axes with 1 unit = 1 px and y pointing down."""

    def __init__(self, fig: Figure, size_px: tuple[int, int]) -> None:
        self.fig, (self.W, self.H) = fig, size_px
        self.ax: Axes = fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, self.W)
        self.ax.set_ylim(self.H, 0)
        self.ax.axis("off")

    @property
    def renderer(self):  # noqa: ANN201 - matplotlib renderer type
        return self.fig.canvas.get_renderer()

    def text(self, x: float, y: float, s: str, size: float, color: str = style.TEXT,
             weight: str = "regular", family: str = style.BODY_FONT, ha: str = "left",
             va: str = "top", **kw) -> Text:
        return self.ax.text(x, y, s, fontsize=style.pt(size), color=color, fontweight=weight,
                            family=family, ha=ha, va=va, zorder=kw.pop("zorder", 3), **kw)

    def width(self, t: Text) -> float:
        return t.get_window_extent(self.renderer).width

    def measure(self, s: str, size: float, weight: str = "regular",
                family: str = style.BODY_FONT) -> float:
        t = self.text(0, 0, s, size, weight=weight, family=family)
        w = self.width(t)
        t.remove()
        return w

    def rbox(self, x: float, y: float, w: float, h: float, r: float, fc: str = "none",
             ec: str = "none", lw: float = 0, z: float = 2) -> None:
        """Rounded rectangle; the radius is clamped so tiny boxes stay valid."""
        if w <= 0 or h <= 0:
            return
        r = min(r, w / 2, h / 2)
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=fc, ec=ec, lw=lw, zorder=z))

    def line(self, x0: float, y0: float, x1: float, y1: float, color: str = style.GRID,
             lw: float = 1.5, z: float = 1) -> None:
        self.ax.plot([x0, x1], [y0, y1], color=color, lw=lw, zorder=z, solid_capstyle="butt")


def fit_text(cv: Canvas, t: Text, max_w: float) -> None:
    """Shorten text with an ellipsis until it fits ``max_w`` px."""
    full = t.get_text()
    for cut in range(len(full), 0, -1):
        if cv.width(t) <= max_w:
            return
        t.set_text(full[:cut - 1].rstrip(" -.") + "…")


def short_name(name: str) -> str:
    """'Maximilian Mittelstädt' -> 'M. Mittelstädt' (single names unchanged)."""
    parts = name.split(" ", 1)
    return name if len(parts) == 1 else f"{parts[0][0]}. {parts[1]}"


def fit_name(cv: Canvas, t: Text, max_w: float) -> None:
    """Full name if it fits, else initial + surname, else ellipsis."""
    if cv.width(t) <= max_w:
        return
    t.set_text(short_name(t.get_text()))
    fit_text(cv, t, max_w)


def wrap_lines(cv: Canvas, text: str, max_w: float, size: float, family: str,
               weight: str, max_lines: int = 2, min_size: float = 40) -> tuple[list[str], float]:
    """Greedy word wrap; shrinks the font until the text fits in ``max_lines``."""
    while True:
        lines, current = [], ""
        for word in text.split():
            trial = f"{current} {word}".strip()
            if not current or cv.measure(trial, size, weight, family) <= max_w:
                current = trial
            else:
                lines.append(current)
                current = word
        lines.append(current)
        if len(lines) <= max_lines or size <= min_size:
            return lines, size
        size -= 2


def season_label(season: int) -> str:
    return f"{season}/{(season + 1) % 100:02d}"


# --------------------------------------------------------------------------- #
# Slide 1 blocks; each returns the y where the next block may start
# --------------------------------------------------------------------------- #
def draw_intro(cv: Canvas, y: float, headline: str, numbers: str, meta: Meta) -> float:
    x, w = MARGIN, cv.W - 2 * MARGIN
    md = (f" · {meta.stage.upper()}" if meta.stage
          else f" · MATCHDAY {meta.matchday}" if meta.matchday else "")
    cv.text(x, y, f"BUNDESLIGA {season_label(meta.season)}{md}", F.overline, style.MUTED,
            weight="semibold")
    y += F.overline + 28
    lines, size = wrap_lines(cv, headline, w, F.headline, style.DISPLAY_FONT, "bold",
                             max_lines=3)
    step = size * 1.16
    for i, line in enumerate(lines):
        cv.text(x, y + i * step, line, size, family=style.DISPLAY_FONT, weight="bold")
    y += len(lines) * step + 26
    t = cv.text(x, y, numbers, F.numbers, weight="medium")
    fit_text(cv, t, w)
    return y + F.numbers


def _legend(cv: Canvas, x_right: float, y: float) -> None:
    """Coloured dots + labels, right-aligned to ``x_right``, centred on ``y``."""
    gap, dot = 28, 9
    widths = [2 * dot + 10 + cv.measure(label, F.label) for _, label, _ in SEGMENTS]
    x = x_right - sum(widths) - gap * (len(SEGMENTS) - 1)
    for (_, label, color), wd in zip(SEGMENTS, widths):
        cv.ax.add_patch(Circle((x + dot, y), dot, color=color, zorder=3))
        cv.text(x + 2 * dot + 10, y, label, F.label, va="center_baseline")
        x += wd + gap


def draw_ranking(cv: Canvas, y: float, bottom: float, table: pd.DataFrame,
                 hero: pd.Series, meta: Meta) -> None:
    """Top-N stacked rounded bars between ``y`` and ``bottom``."""
    x, w = MARGIN, cv.W - 2 * MARGIN
    top = table.head(meta.top_n).reset_index(drop=True)
    cv.text(x, y, f"Attacking involvement per 90 · top {len(top)}", F.label, style.MUTED)
    cv.text(x, y + F.label + 10, f"min. {meta.min_minutes} minutes", F.label, style.MUTED)
    _legend(cv, x + w, y + F.label + 10 + F.label / 2)

    rows_y = y + 2 * F.label + 44
    tick_h = F.label + 18
    row_h = (bottom - tick_h - rows_y) / max(len(top), 1)
    bar_h = min(28.0, row_h * 0.42)

    rank_r = x + cv.measure("10", F.body, "bold")
    name_x = rank_r + 18
    chip_w = cv.measure("WWW", F.label, "semibold") + 18
    value_w = cv.measure("0.00", F.body, "bold")
    bar_x = x + 430
    chip_r = bar_x - 26
    bar_w = x + w - value_w - 20 - bar_x
    top_value = float(top["involvement_p90"].max())
    step = 0.2 if 0.2 * bar_w / max(top_value, 0.2) >= 80 else 0.4
    vmax = max(math.ceil(top_value / step - 1e-9) * step, step)
    scale = bar_w / vmax
    rows_bottom = rows_y + len(top) * row_h

    for k in range(int(round(vmax / step)) + 1):
        gx = bar_x + k * step * scale
        cv.line(gx, rows_y, gx, rows_bottom)
        cv.text(gx, rows_bottom + 12, f"{k * step:.1f}", F.label, style.MUTED, ha="center")

    for i, row in top.iterrows():
        cy = rows_y + (i + 0.5) * row_h
        is_hero = row["id"] == hero["id"]
        weight = "bold" if is_hero else "regular"
        if is_hero:
            cv.rbox(x - 14, cy - row_h / 2 + 5, w + 28, row_h - 10, 14,
                    fc=style.BACKGROUND, ec=style.TEXT, lw=1.5, z=1.5)
        cv.text(rank_r, cy, str(row["rank"]), F.body, style.MUTED if not is_hero else style.TEXT,
                weight=weight, ha="right", va="center_baseline")
        name = cv.text(name_x, cy, row["player_name"], F.body, weight=weight,
                       va="center_baseline")
        fit_name(cv, name, chip_r - chip_w - 16 - name_x)
        cv.rbox(chip_r - chip_w, cy - 17, chip_w, 34, 8, fc=style.GRID)
        cv.text(chip_r - chip_w / 2, cy, row["team_code"], F.label, weight="semibold",
                ha="center", va="center_baseline")
        left = bar_x
        for col, _, color in SEGMENTS:
            seg_w = float(row[col]) * scale
            cv.rbox(left, cy - bar_h / 2, seg_w - 3, bar_h, bar_h / 2, fc=color, z=3)
            left += seg_w
        cv.text(x + w, cy, f"{row['involvement_p90']:.2f}", F.body, ha="right",
                va="center_baseline", weight="bold" if is_hero else "medium")


def draw_footer(cv: Canvas, meta: Meta) -> float:
    """Source and date left, handle right. Returns the footer's top y."""
    y = cv.H - MARGIN + 16 - F.label
    x, w = MARGIN, cv.W - 2 * MARGIN
    cv.line(x, y - 22, x + w, y - 22)
    cv.text(x, y, f"Data: {meta.credit} · as of {meta.as_of:%d.%m.%Y}", F.label, style.MUTED)
    cv.text(x + w, y, meta.handle, F.label, weight="semibold", ha="right")
    return y - 22


# --------------------------------------------------------------------------- #
# Quality check: overlapping or clipped text
# --------------------------------------------------------------------------- #
def text_problems(fig: Figure, pad_px: float = 1.0) -> list[str]:
    """Overlapping texts and texts outside the figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes: list[tuple[str, Bbox]] = [
        (t.get_text(), t.get_window_extent(renderer)) for t in fig.findobj(Text)
        if t.get_visible() and t.get_text().strip()]
    problems = [f"clipped: {s!r}" for s, b in boxes
                if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height]
    for (s1, b1), (s2, b2) in combinations(boxes, 2):
        # line boxes include ascender/descender space; ignore overlaps < 25% of a line
        y_tol = max(pad_px, 0.25 * min(b1.height, b2.height))
        if (min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > pad_px
                and min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > y_tol):
            problems.append(f"overlap: {s1!r} <> {s2!r}")
    return problems


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def new_canvas(size_px: tuple[int, int] = SIZE_4X5) -> Canvas:
    style.apply_style()
    w, h = size_px
    return Canvas(plt.figure(figsize=(w / 100, h / 100), dpi=100), size_px)


def render_slide1(table: pd.DataFrame, hero: pd.Series, headline: str, numbers: str,
                  meta: Meta) -> Figure:
    cv = new_canvas()
    y = draw_intro(cv, MARGIN, headline, numbers, meta)
    footer_top = draw_footer(cv, meta)
    draw_ranking(cv, y + 64, footer_top - 28, table, hero, meta)
    return cv.fig


def slug(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return "-".join(ascii_name.lower().split())


def save(fig: Figure, out_dir: Path, hero_name: str, slide: str) -> list[Path]:
    """PNG at 2x pixel density plus SVG. Returns the written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"xgchain_{slug(hero_name)}_{slide}"
    png, svg = out_dir / f"{stem}.png", out_dir / f"{stem}.svg"
    fig.savefig(png, dpi=200)
    fig.savefig(svg)
    plt.close(fig)
    return [png, svg]
