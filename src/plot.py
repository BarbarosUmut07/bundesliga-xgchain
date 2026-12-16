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
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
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
    season_end: date | None = None   # last match of a finished season; replaces "as of"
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
             ec: str = "none", lw: float = 0, z: float = 2, ls: str = "solid") -> None:
        """Rounded rectangle; the radius is clamped so tiny boxes stay valid."""
        if w <= 0 or h <= 0:
            return
        r = min(r, w / 2, h / 2)
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls))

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
def draw_intro(cv: Canvas, y: float, headline: str, sub: str, meta: Meta,
               sub_size: float = F.numbers, sub_color: str = style.TEXT,
               sub_weight: str = "medium", sub_lines: int = 1) -> float:
    """Overline, headline (up to 3 lines) and one sub-line block. Returns the bottom y."""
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
    sub_rows, sub_px = wrap_lines(cv, sub, w, sub_size, style.BODY_FONT, sub_weight,
                                  max_lines=sub_lines, min_size=min(sub_size, F.body))
    for i, line in enumerate(sub_rows):
        t = cv.text(x, y + i * sub_px * 1.3, line, sub_px, sub_color, weight=sub_weight)
        fit_text(cv, t, w)
    return y + (len(sub_rows) - 1) * sub_px * 1.3 + sub_px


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
                 hero: pd.Series, meta: Meta, compare: pd.Series | None = None) -> None:
    """Top-N stacked rounded bars between ``y`` and ``bottom``.

    A hero ranked outside the top N gets an extra row at the end, after a gap line.
    """
    x, w = MARGIN, cv.W - 2 * MARGIN
    top = table.head(meta.top_n)
    n_top = len(top)
    focus_ids = [hero["id"]] + ([compare["id"]] if compare is not None else [])
    missing = [pid for pid in focus_ids if not (top["id"] == pid).any()]
    if missing:   # hero / comparison outside the top N: extra rows in rank order
        top = pd.concat([top, table[table["id"].isin(missing)].sort_values("rank")])
    top = top.reset_index(drop=True)
    cv.text(x, y, f"Attacking involvement per 90 · top {n_top}", F.label, style.MUTED)
    cv.text(x, y + F.label + 10, f"min. {meta.min_minutes} minutes", F.label, style.MUTED)
    _legend(cv, x + w, y + F.label + 10 + F.label / 2)

    rows_y = y + 2 * F.label + 44
    tick_h = F.label + 18
    row_h = (bottom - tick_h - rows_y) / max(len(top), 1)
    bar_h = min(28.0, row_h * 0.42)

    rank_r = x + cv.measure(str(top["rank"].max()), F.body, "bold")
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

    if len(top) > n_top:                       # hero outside the top N: gap marker
        gy = rows_y + n_top * row_h
        cv.ax.plot([x, x + w], [gy, gy], color=style.MUTED, lw=1.5, ls=(0, (2, 4)), zorder=1)
    for i, row in top.iterrows():
        cy = rows_y + (i + 0.5) * row_h
        is_hero = row["id"] == hero["id"]
        is_compare = compare is not None and row["id"] == compare["id"]
        weight = "bold" if is_hero else "semibold" if is_compare else "regular"
        if is_hero:
            cv.rbox(x - 14, cy - row_h / 2 + 5, w + 28, row_h - 10, 14,
                    fc=style.BACKGROUND, ec=style.TEXT, lw=1.5, z=1.5)
        elif is_compare:
            cv.rbox(x - 14, cy - row_h / 2 + 5, w + 28, row_h - 10, 14,
                    fc=style.BACKGROUND, ec=style.TEXT, lw=1.2, z=1.5, ls="--")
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


# ---- slide 2: scorer or builder? ----------------------------------------- #
DOT_GREY = "#A8ADB4"       # context dots: soft, solid grey
DOT_S = 120                # marker area (pt^2) of a context dot
HERO_S = 430
X_COL, Y_COL = "scorer_p90", "xGBuildup_p90"
LABEL_GAP = 8              # px between a dot's edge and its label


def scorer_builder(group: pd.DataFrame) -> pd.DataFrame:
    """Adds x = npxG/90 + xA/90 (shots and final passes); y is xGBuildup/90."""
    return group.assign(scorer_p90=group["npxG_p90"] + group["xA_p90"])


def label_picks(df: pd.DataFrame, skip: set[str], per_axis: int) -> pd.DataFrame:
    """Top ``per_axis`` players by xGBuildup/90, then top ``per_axis`` by npxG+xA/90,
    leaving out the ids in ``skip`` (hero, compare) and anyone already picked."""
    pool = df[~df["id"].isin(skip)]
    builders = pool.nlargest(per_axis, Y_COL)
    scorers = pool[~pool["id"].isin(builders["id"])].nlargest(per_axis, X_COL)
    return pd.concat([builders, scorers])


def _offsets(r: float) -> list[tuple[float, float, str, str]]:
    """Label anchor offsets (display px, y up) around a dot of radius r."""
    g = r + LABEL_GAP
    d = g * 0.75
    return [(g, 0, "left", "center_baseline"), (-g, 0, "right", "center_baseline"),
            (0, g, "center", "bottom"), (0, -g, "center", "top"),
            (d, d, "left", "bottom"), (-d, d, "right", "bottom"),
            (d, -d, "left", "top"), (-d, -d, "right", "top")]


def place_label(ax: Axes, row: pd.Series, size: float, weight: str, r_px: float,
                taken: list[Bbox], dots: np.ndarray, area: Bbox,
                lines: tuple[float, float] | None = None, dot_r: float = 0.0,
                strict: bool = True, diagonals: bool = True,
                spots: list[tuple[float, float, str, str]] | None = None) -> Text | None:
    """Put a name next to its dot, or skip it.

    strict: the label may not touch any dot (radius ``dot_r``) or cross a median line
    (display x, y in ``lines``). Not strict: the free spot covering the fewest dots wins.
    diagonals=False keeps a label directly beside, above or below its dot.
    spots: explicit anchor offsets (display px from the dot centre), tried in order.
    """
    renderer = ax.figure.canvas.get_renderer()
    px, py = ax.transData.transform((row[X_COL], row[Y_COL]))
    inv = ax.transData.inverted()
    best, best_score = None, None
    if spots is None:
        spots = _offsets(r_px) if diagonals else _offsets(r_px)[:4]
    for dx, dy, ha, va in spots:
        t = ax.text(*inv.transform((px + dx, py + dy)), row["player_name"],
                    fontsize=style.pt(size), fontweight=weight, color=style.TEXT, ha=ha, va=va,
                    zorder=6, path_effects=[pe.withStroke(linewidth=4,
                                                          foreground=style.BACKGROUND)])
        b = t.get_window_extent(renderer)
        ok = (area.x0 <= b.x0 and b.x1 <= area.x1 and area.y0 <= b.y0 and b.y1 <= area.y1
              and not any(b.overlaps(o) for o in taken))
        pad = dot_r + 3
        covered = int(((dots[:, 0] >= b.x0 - pad) & (dots[:, 0] <= b.x1 + pad)
                       & (dots[:, 1] >= b.y0 - pad) & (dots[:, 1] <= b.y1 + pad)).sum())
        crosses = lines is not None and (b.x0 - 4 < lines[0] < b.x1 + 4
                                         or b.y0 - 4 < lines[1] < b.y1 + 4)
        if strict:
            ok = ok and covered == 0 and not crosses
        if ok and (best_score is None or covered < best_score):
            if best is not None:
                best.remove()
            best, best_score = t, covered
            best.anchor = (px + dx, py + dy)  # type: ignore[attr-defined]
            if strict:
                break                     # spots are in order of preference
        else:
            t.remove()
    if best is not None:
        taken.append(best.get_window_extent(renderer).padded(4))
        best.covered = best_score  # type: ignore[attr-defined]
    return best


LEADER_REACH = 330          # px: furthest a label's centre may move from its dot
LEADER_MIN = 6              # px of extra gap from which a leader line is drawn
LEADER_COST = 24            # px: a spot that needs a leader must be this much closer


def _facing_point(px: float, py: float, x0: float, x1: float, y0: float,
                  y1: float) -> tuple[float, float]:
    """Midpoint of the label side that faces the dot (left/right side if the dot is
    beside the box, top/bottom side if it is above or below)."""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if px < x0 or px > x1:
        return (x0 if px < x0 else x1), cy
    return cx, (y0 if py < y0 else y1)


def _segment_clear(p0: tuple[float, float], p1: tuple[float, float], dots: np.ndarray,
                   dot_r: float, lines: tuple[float, float], boxes: list[Bbox]) -> bool:
    """A leader from p0 to p1 crosses no median line, passes no dot and no other label."""
    (x0, y0), (x1, y1) = p0, p1
    if (x0 - lines[0]) * (x1 - lines[0]) < 0 or (y0 - lines[1]) * (y1 - lines[1]) < 0:
        return False
    pts = np.array([x0, y0]) + np.linspace(0, 1, 24)[:, None] * np.array([x1 - x0, y1 - y0])
    if len(dots):
        d = np.hypot(pts[:, None, 0] - dots[None, :, 0], pts[:, None, 1] - dots[None, :, 1])
        if (d <= dot_r + 3).any():
            return False
    return not any(((pts[:, 0] > b.x0) & (pts[:, 0] < b.x1)
                    & (pts[:, 1] > b.y0) & (pts[:, 1] < b.y1)).any() for b in boxes)


def place_with_leader(ax: Axes, row: pd.Series, size: float, weight: str, r_px: float,
                      taken: list[Bbox], dots: np.ndarray, area: Bbox,
                      lines: tuple[float, float], dot_r: float) -> Text | None:
    """The clean spot nearest the dot: no dot, median line or other label inside it.
    Right beside the dot when possible; further out it gets a thin leader line."""
    renderer = ax.figure.canvas.get_renderer()
    px, py = ax.transData.transform((row[X_COL], row[Y_COL]))
    style_kw = dict(fontsize=style.pt(size), fontweight=weight, color=style.TEXT,
                    zorder=6, path_effects=[pe.withStroke(linewidth=4,
                                                          foreground=style.BACKGROUND)])
    probe = ax.text(row[X_COL], row[Y_COL], row["player_name"], **style_kw)
    ext = probe.get_window_extent(renderer)
    probe.remove()
    w, h = ext.width, ext.height
    g = r_px + LABEL_GAP
    pad = dot_r + 3
    best = None
    for cy in py + np.arange(-LEADER_REACH / 2, LEADER_REACH / 2 + 1, 6):
        for cx in px + np.arange(-LEADER_REACH, LEADER_REACH + 1, 6):
            x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
            if x0 - 2 < px < x1 + 2 and y0 - 2 < py < y1 + 2:
                continue                                    # on top of its own dot
            nx, ny = _facing_point(px, py, x0, x1, y0, y1)
            gap = math.hypot(nx - px, ny - py)
            leader = gap > g + LEADER_MIN
            score = gap + (LEADER_COST if leader else 0)
            if gap < g - 0.5 or (best is not None and score >= best[0]):
                continue
            if not (area.x0 <= x0 and x1 <= area.x1 and area.y0 <= y0 and y1 <= area.y1):
                continue
            if x0 - 4 < lines[0] < x1 + 4 or y0 - 4 < lines[1] < y1 + 4:
                continue
            box = Bbox([[x0, y0], [x1, y1]])
            if any(box.overlaps(o) for o in taken):
                continue
            if len(dots) and ((dots[:, 0] >= x0 - pad) & (dots[:, 0] <= x1 + pad)
                              & (dots[:, 1] >= y0 - pad) & (dots[:, 1] <= y1 + pad)).any():
                continue
            if leader:
                ux, uy = (nx - px) / gap, (ny - py) / gap
                p0 = (px + ux * (r_px + 2), py + uy * (r_px + 2))
                p1 = (nx - ux * 4, ny - uy * 4)
                if not _segment_clear(p0, p1, dots, dot_r, lines, taken):
                    continue
            best = (score, cx, cy, leader, box)
    if best is None:
        return None
    _, cx, cy, leader, box = best
    inv = ax.transData.inverted()
    t = ax.text(*inv.transform((cx, cy)), row["player_name"], ha="center", va="center",
                **style_kw)
    t.covered = 0  # type: ignore[attr-defined]
    taken.append(t.get_window_extent(renderer).padded(4))
    if leader:
        nx, ny = _facing_point(px, py, box.x0, box.x1, box.y0, box.y1)
        gap = math.hypot(nx - px, ny - py)
        ux, uy = (nx - px) / gap, (ny - py) / gap
        a = inv.transform((px + ux * (r_px + 2), py + uy * (r_px + 2)))
        b = inv.transform((nx - ux * 4, ny - uy * 4))
        ax.plot([a[0], b[0]], [a[1], b[1]], color=style.MUTED, lw=1.0, zorder=3,
                solid_capstyle="round")
    return t


SHORTEN_COST = 3   # a shorter hero name must hide this many fewer dots to be preferred


def place_hero_label(ax: Axes, hero: pd.Series, r_px: float, taken: list[Bbox],
                     dots: np.ndarray, area: Bbox, lines: tuple[float, float],
                     dot_r: float) -> Text | None:
    """Full name, 'J. Surname' or surname at a clean spot (no dot, no median line).
    If none is clean, the spot hiding the fewest dots; as a last resort, any spot."""
    name = hero["player_name"]
    variants = list(dict.fromkeys([name, short_name(name), name.split(" ", 1)[-1]]))
    for strict in (True, False):
        best, best_cost, best_taken = None, None, None
        for step, text in enumerate(variants):
            named = hero.copy()
            named["player_name"] = text
            trial = list(taken)
            label = place_label(ax, named, F.body, "bold", r_px, trial, dots, area,
                                lines, dot_r, strict)
            if label is None:
                continue
            cost = label.covered + SHORTEN_COST * step
            if best_cost is None or cost < best_cost:
                if best is not None:
                    best.remove()
                best, best_cost, best_taken = label, cost, trial
            else:
                label.remove()
        if best is not None:
            taken[:] = best_taken
            return best
    return place_label(ax, hero, F.body, "bold", r_px, [], dots, ax.figure.bbox, strict=False)


def _dot_radius_px(fig: Figure, s: float) -> float:
    return math.sqrt(s) / 2 * fig.dpi / 72


COMPARE_S = 260


def draw_scatter(cv: Canvas, top: float, bottom: float, group: pd.DataFrame,
                 hero: pd.Series, per_axis: int = 2,
                 compare: pd.Series | None = None) -> None:
    """Grey dots, the hero in colour, two median lines. Names: hero, compare, and the
    top ``per_axis`` players by xGBuildup/90 and by npxG+xA/90.

    No name may touch a dot or cross a median line. A name that cannot sit beside its
    dot moves to the nearest clean spot with a thin leader line.
    """
    df = scorer_builder(group)
    h = df[df["id"] == hero["id"]].iloc[0]
    left, right = MARGIN + 56, cv.W - MARGIN
    ax_box = (left, top + F.label + 18, right - left, bottom - (top + F.label + 18) - 76)
    ax = cv.fig.add_axes((ax_box[0] / cv.W, 1 - (ax_box[1] + ax_box[3]) / cv.H,
                          ax_box[2] / cv.W, ax_box[3] / cv.H))
    ax.set_facecolor("none")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, labelsize=style.pt(F.label), colors=style.MUTED, pad=10)
    step = 0.2
    xmax = math.ceil(df[X_COL].max() / step + 0.25) * step
    ymax = math.ceil(df[Y_COL].max() / step + 0.25) * step
    ax.set_xlim(-0.02 * xmax, xmax)       # small pad so dots at 0 are not clipped
    ax.set_ylim(-0.03 * ymax, ymax)
    ax.set_xticks(np.arange(0, xmax + 1e-9, 0.4))
    ax.set_yticks(np.arange(0, ymax + 1e-9, 0.2))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}")
    ax.yaxis.set_major_formatter(lambda v, _: "" if v == 0 else f"{v:.1f}")
    ax.grid(True, color=style.GRID, lw=1.2, zorder=0)
    ax.set_axisbelow(True)

    mx, my = float(df[X_COL].median()), float(df[Y_COL].median())
    ax.axvline(mx, color=style.MUTED, lw=1.3, zorder=1)
    ax.axhline(my, color=style.MUTED, lw=1.3, zorder=1)

    focus = {hero["id"]} | ({compare["id"]} if compare is not None else set())
    others = df[~df["id"].isin(focus)]
    ax.scatter(others[X_COL], others[Y_COL], s=DOT_S, color=DOT_GREY,
               edgecolor=style.BACKGROUND, lw=1.0, zorder=2)
    c = df[df["id"] == compare["id"]].iloc[0] if compare is not None else None
    if c is not None:
        ax.scatter(c[X_COL], c[Y_COL], s=COMPARE_S, color=style.TEXT,
                   edgecolor=style.BACKGROUND, lw=1.5, zorder=4)
    ax.scatter(h[X_COL], h[Y_COL], s=HERO_S, color=style.BUILDUP, edgecolor=style.TEXT,
               lw=1.8, zorder=5)

    cv.text(left - 56, top, "xGBuildup per 90  ↑", F.label, style.MUTED)
    cv.text(right, bottom - F.label, "npxG + xA per 90  →", F.label, style.MUTED, ha="right")

    cv.fig.canvas.draw()
    renderer = cv.renderer
    area = ax.get_window_extent(renderer)
    dots = ax.transData.transform(df[[X_COL, Y_COL]].to_numpy())
    hx, hy = ax.transData.transform((h[X_COL], h[Y_COL]))
    r_hero, r_dot = _dot_radius_px(cv.fig, HERO_S), _dot_radius_px(cv.fig, DOT_S)
    lines = tuple(ax.transData.transform((mx, my)))
    # dots that labels must avoid: every dot except the one a label belongs to
    def others_than(pid: str) -> np.ndarray:
        return dots[(df["id"] != pid).to_numpy()]

    taken = [Bbox([[hx - r_hero, hy - r_hero], [hx + r_hero, hy + r_hero]])]
    r_cmp = _dot_radius_px(cv.fig, COMPARE_S)
    if c is not None:
        cx, cy = ax.transData.transform((c[X_COL], c[Y_COL]))
        taken.append(Bbox([[cx - r_cmp, cy - r_cmp], [cx + r_cmp, cy + r_cmp]]))
    place_hero_label(ax, h, r_hero, taken, others_than(h["id"]), area, lines, r_dot)
    picks = [(c, F.label + 2, "semibold", r_cmp)] if c is not None else []
    picks += [(row, F.label, "regular", r_dot)
              for _, row in label_picks(df, focus, per_axis).iterrows()]
    for row, size, weight, r in picks:
        x0, y0 = ax.transData.transform((row[X_COL], row[Y_COL]))
        taken.append(Bbox([[x0 - r, y0 - r], [x0 + r, y0 + r]]))
    for row, size, weight, r in picks:
        if place_with_leader(ax, row, size, weight, r, taken, others_than(row["id"]),
                             area, lines, r_dot) is None:
            place_label(ax, row, size, weight, r, taken, others_than(row["id"]), area,
                        lines, r_dot, strict=False)


def draw_footer(cv: Canvas, meta: Meta) -> float:
    """Source and date left, handle right; the date moves to a second line if the
    one-line version would run into the handle. Returns the footer's top y."""
    x, w = MARGIN, cv.W - 2 * MARGIN
    when = (f"Season ended {meta.season_end:%d.%m.%Y}" if meta.season_end
            else f"as of {meta.as_of:%d.%m.%Y}")
    one_line = f"Data: {meta.credit} · {when}"
    room = w - cv.measure(meta.handle, F.label, "semibold") - 32
    lines = [one_line] if cv.measure(one_line, F.label) <= room else [f"Data: {meta.credit}", when]
    step = F.label * 1.35
    y = cv.H - MARGIN + 16 - F.label - (len(lines) - 1) * step
    cv.line(x, y - 22, x + w, y - 22)
    for i, line in enumerate(lines):
        cv.text(x, y + i * step, line, F.label, style.MUTED)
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
                  meta: Meta, compare: pd.Series | None = None,
                  compare_numbers: str | None = None) -> Figure:
    """``compare`` adds a second, dashed-outline row and a muted numbers line for them."""
    cv = new_canvas()
    y = draw_intro(cv, MARGIN, headline, numbers, meta)
    if compare is not None and compare_numbers:
        t = cv.text(MARGIN, y + 16, compare_numbers, F.body, style.MUTED)
        fit_text(cv, t, cv.W - 2 * MARGIN)
        y += 16 + F.body
    footer_top = draw_footer(cv, meta)
    draw_ranking(cv, y + 56, footer_top - 28, table, hero, meta, compare)
    return cv.fig


def render_slide2(group: pd.DataFrame, hero: pd.Series, meta: Meta,
                  per_axis: int = 2, compare: pd.Series | None = None) -> Figure:
    cv = new_canvas()
    sub = (f"Each dot is one of {len(group)} midfielders and forwards with "
           f"{meta.min_minutes}+ minutes. Lines mark the medians.")
    y = draw_intro(cv, MARGIN, "Scorer or builder?", sub, meta, sub_size=F.body,
                   sub_color=style.MUTED, sub_weight="regular", sub_lines=2)
    footer_top = draw_footer(cv, meta)
    draw_scatter(cv, y + 44, footer_top - 24, group, hero, per_axis, compare)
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
