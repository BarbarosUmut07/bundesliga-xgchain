"""The graphic: a dark 'data card' built from five blocks.

Headline, hero card, ranking, role map and footer each draw inside a pixel box
``(x, y, w, h)`` measured from the top-left corner at 1x size. Most drawing
happens on a full-figure canvas axes whose units are pixels, so rounded shapes
stay round; the role map uses its own axes. A ``Layout`` only arranges boxes,
so the 4:5 and 16:9 versions share every drawing function.
"""
from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from adjustText import adjust_text  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

from src import style  # noqa: E402
from src.insights import (HeroError, Kpi, find_player, group_split, ordinal,  # noqa: E402
                          value_split)

Box = tuple[float, float, float, float]  # x, y, w, h in px from the top-left corner
SEGMENTS = [("npxG_p90", "npxG", style.NPXG), ("xA_p90", "xA", style.XA),
            ("xGBuildup_p90", "xGBuildup", style.BUILDUP)]


@dataclass(frozen=True)
class Meta:
    """Non-statistical inputs: labels, colours, footer data."""

    matchday: int | None
    as_of: date
    min_minutes: int
    accent: str = style.DEFAULT_ACCENT
    handle: str = "@BarbarosUmut07"
    highlights: tuple[str, ...] = ()
    top_n: int = 12
    n_labels: int = 7
    sample: bool = False


@dataclass(frozen=True)
class Fonts:
    """Font sizes in px at 1x. Body text never goes below 22 px."""

    overline: float = 22
    headline: float = 42
    tag: float = 24
    body: float = 22
    card_value: float = 26
    title: float = 30
    chip: float = 20
    small: float = 20      # tick labels, zone labels, segment percentages, footer
    note: float = 17       # one-line method note
    stamp: float = 110


@dataclass(frozen=True)
class Layout:
    name: str
    size_px: tuple[int, int]
    headline: Box
    card: Box
    ranking: Box
    rolemap: Box
    footer: Box
    row_h: float = 27
    name_col: float = 360          # ranking: box left -> start of the bars
    bar_h: float = 16              # ranking bar thickness
    card_stacked: bool = False     # hero card: value split below (True) or beside (False)
    pct_row: float = 54            # hero card: step between percentile rows
    split_row: float = 50          # hero card: step between the two value-split bars
    fonts: Fonts = field(default_factory=Fonts)


PORTRAIT = Layout(
    name="4x5", size_px=(1080, 1350),
    headline=(60, 44, 960, 172),
    card=(60, 232, 960, 196),
    ranking=(60, 458, 960, 404),
    rolemap=(60, 884, 960, 352),
    footer=(60, 1250, 960, 84),
)
WIDE = Layout(
    name="16x9", size_px=(1920, 1080),
    headline=(64, 60, 600, 260),
    card=(64, 472, 600, 428),
    ranking=(724, 60, 600, 840),
    rolemap=(1384, 60, 472, 840),
    footer=(64, 940, 1792, 90),
    row_h=58, name_col=300, bar_h=22, card_stacked=True, pct_row=72, split_row=62,
)
LAYOUTS = {"4x5": PORTRAIT, "16x9": WIDE}


# --------------------------------------------------------------------------- #
# Canvas: pixel-unit drawing helpers
# --------------------------------------------------------------------------- #
class Canvas:
    """Full-figure axes with 1 unit = 1 px and y pointing down."""

    def __init__(self, fig: Figure, size_px: tuple[int, int]) -> None:
        self.fig, (self.W, self.H) = fig, size_px
        self.ax = fig.add_axes((0, 0, 1, 1), zorder=0)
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

    def rbox(self, x: float, y: float, w: float, h: float, r: float, fc: str = "none",
             ec: str = "none", lw: float = 0, z: float = 2, alpha: float = 1.0) -> None:
        """Rounded rectangle; the radius is clamped so tiny boxes stay valid."""
        if w <= 0 or h <= 0:
            return
        r = min(r, w / 2, h / 2)
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha))

    def line(self, x0: float, y0: float, x1: float, y1: float, color: str = style.GRID,
             lw: float = 1.0, z: float = 1) -> None:
        self.ax.plot([x0, x1], [y0, y1], color=color, lw=lw, zorder=z, solid_capstyle="butt")

    def axes_in(self, box: Box) -> Axes:
        """A regular axes occupying a pixel box."""
        x, y, w, h = box
        return self.fig.add_axes((x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H),
                                 zorder=1)


def fit_text(cv: Canvas, t: Text, max_w: float) -> None:
    """Shorten text with an ellipsis until it fits ``max_w`` px."""
    full = t.get_text()
    for cut in range(len(full), 0, -1):
        if cv.width(t) <= max_w:
            return
        t.set_text(full[:cut - 1].rstrip(" -.") + "…")


def short_name(name: str) -> str:
    """'Maximilian Sanisnis' -> 'M. Sanisnis' (single names unchanged)."""
    parts = name.split(" ", 1)
    return name if len(parts) == 1 else f"{parts[0][0]}. {parts[1]}"


def surname(name: str) -> str:
    return name.split(" ", 1)[-1]


def fit_name(cv: Canvas, t: Text, max_w: float) -> None:
    """Full name if it fits, else initial + surname, else ellipsis."""
    if cv.width(t) <= max_w:
        return
    t.set_text(short_name(t.get_text()))
    fit_text(cv, t, max_w)


def wrap_lines(cv: Canvas, text: str, max_w: float, size: float, family: str,
               weight: str, max_lines: int = 2) -> tuple[list[str], float]:
    """Greedy word wrap; shrinks the font until the text fits in ``max_lines``."""
    while True:
        probe = cv.text(0, 0, "", size, family=family, weight=weight)
        lines, current = [], ""
        for word in text.split():
            trial = f"{current} {word}".strip()
            probe.set_text(trial)
            if cv.width(probe) <= max_w or not current:
                current = trial
            else:
                lines.append(current)
                current = word
        lines.append(current)
        probe.remove()
        if len(lines) <= max_lines or size <= 16:
            return lines, size
        size -= 2


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #
def draw_headline(cv: Canvas, box: Box, hero: pd.Series, headline: str, meta: Meta,
                  f: Fonts) -> None:
    x, y, w, _ = box
    md = f" · MATCHDAY {meta.matchday}" if meta.matchday else ""
    cv.text(x, y, f"BUNDESLIGA 2026/27{md}", f.overline, style.MUTED, weight="semibold")
    lines, size = wrap_lines(cv, headline, w, f.headline, style.DISPLAY_FONT, "bold")
    ly = y + f.overline + 18
    for line in lines:
        cv.text(x, ly, line, size, family=style.DISPLAY_FONT, weight="bold")
        ly += size * 1.12
    name = cv.text(x, ly + 18, hero["player_name"], f.tag, weight="bold")
    fit_name(cv, name, w * 0.6)
    minutes = f"{int(hero['time']):,} min"
    cv.text(x + cv.width(name), ly + 18, f" · {hero['team_code']} · {minutes}", f.tag,
            style.MUTED)


def _percentile_row(cv: Canvas, x: float, y: float, w: float, kpi: Kpi, f: Fonts) -> None:
    cv.text(x, y, kpi.label, f.body, style.MUTED)
    track_y, track_h, value_w = y + 33, 8, 150
    track_w = w - value_w
    cv.rbox(x, track_y, track_w, track_h, 4, fc=style.GRID)
    cv.rbox(x, track_y, max(track_h, track_w * kpi.pct), track_h, 4, fc=style.TEXT, z=3)
    v = cv.text(x + track_w + 16, track_y + track_h / 2, kpi.text, f.card_value,
                family=style.DISPLAY_FONT, weight="bold", va="center_baseline")
    cv.text(x + track_w + 16 + cv.width(v) + 10, track_y + track_h / 2, ordinal(kpi.rank),
            f.body, style.MUTED, va="center_baseline")


def _split_bar(cv: Canvas, x: float, y: float, w: float, h: float,
               shares: tuple[float, ...], f: Fonts, gap: float = 4) -> None:
    """100% stacked bar of rounded segments with percentages inside when they fit."""
    left = x
    usable = w - gap * (len(shares) - 1)
    for share, (_, _, color) in zip(shares, SEGMENTS):
        seg_w = usable * share
        cv.rbox(left, y, seg_w, h, h / 2, fc=color)
        label = cv.text(left + seg_w / 2, y + h / 2, f"{share:.0%}", f.small, style.ON_SEGMENT,
                        weight="semibold", ha="center", va="center_baseline", zorder=4)
        if cv.width(label) + 12 > seg_w:
            label.remove()
        left += seg_w + gap


CARD_PAD = 26


def draw_hero_card(cv: Canvas, box: Box, group: pd.DataFrame, hero: pd.Series,
                   kpis: list[Kpi], lay: Layout) -> None:
    """Percentile bars and the value split, side by side or stacked."""
    x, y, w, h = box
    f, stacked, pct_row = lay.fonts, lay.card_stacked, lay.pct_row
    cv.rbox(x, y, w, h, 20, fc=style.CARD, z=1)
    pad = CARD_PAD
    left_w = (w - 2 * pad) if stacked else (w * 0.54 - pad)
    for i, kpi in enumerate(kpis):
        _percentile_row(cv, x + pad, y + pad - 4 + i * pct_row, left_w, kpi, f)
    if stacked:
        rx, ry = x + pad, y + pad - 4 + 3 * pct_row + 22
        cv.line(rx, ry - 12, x + w - pad, ry - 12)
    else:
        rx, ry = x + pad + left_w + 44, y + pad - 4
    _value_split_block(cv, rx, ry, x + w - pad - rx, group, hero, f, lay.split_row)


def _value_split_block(cv: Canvas, x: float, y: float, w: float, group: pd.DataFrame,
                       hero: pd.Series, f: Fonts, step: float) -> None:
    cv.text(x, y, "How his value splits", f.body, weight="semibold")
    label_w = 142
    rows = [(surname(hero["player_name"]), value_split(hero), style.TEXT),
            ("Group avg.", group_split(group), style.MUTED)]
    for i, (label, shares, color) in enumerate(rows):
        by = y + 42 + i * step
        t = cv.text(x, by + 15, label, f.body, color, va="center_baseline",
                    weight="semibold" if i == 0 else "regular")
        fit_text(cv, t, label_w - 10)
        _split_bar(cv, x + label_w, by, w - label_w, 30, shares, f)


def _legend_width(cv: Canvas, f: Fonts) -> float:
    widths = []
    for _, label, _ in SEGMENTS:
        t = cv.text(0, 0, label, f.body)
        widths.append(22 + cv.width(t) + 28)
        t.remove()
    return sum(widths) - 28


def _legend_dots(cv: Canvas, x: float, y: float, f: Fonts) -> None:
    for _, label, color in SEGMENTS:
        cv.ax.add_patch(plt.Circle((x + 7, y), 7, color=color, zorder=3))
        t = cv.text(x + 22, y, label, f.body, style.MUTED, va="center_baseline")
        x += 22 + cv.width(t) + 28


def draw_ranking(cv: Canvas, box: Box, table: pd.DataFrame, hero: pd.Series, meta: Meta,
                 lay: Layout) -> None:
    x, y, w, _ = box
    f = lay.fonts
    top = table.head(meta.top_n).reset_index(drop=True)
    title = cv.text(x, y, f"The engine room: top {len(top)}", f.title,
                    family=style.DISPLAY_FONT, weight="bold")
    legend_w = _legend_width(cv, f)
    extra = 0.0
    if cv.width(title) + 32 + legend_w <= w:        # legend on the title line
        _legend_dots(cv, x + w - legend_w, y + 17, f)
    else:                                           # narrow panel: legend below the title
        _legend_dots(cv, x, y + 62, f)
        extra = 40.0

    rank_r, name_x = x + 30, x + 44
    value_w = 64
    bar_x = x + lay.name_col
    bar_w = x + w - value_w - 14 - bar_x
    chip_r = bar_x - 16
    vmax = math.ceil(float(top["involvement_p90"].max()) / 0.2 - 1e-9) * 0.2
    scale = bar_w / vmax
    rows_y = y + 54 + extra
    rows_bottom = rows_y + len(top) * lay.row_h

    label_every = 1 if 0.2 * scale >= 56 else 2            # keep tick labels apart
    for k in range(int(round(vmax / 0.2)) + 1):           # light vertical gridlines
        gx = bar_x + k * 0.2 * scale
        cv.line(gx, rows_y - 6, gx, rows_bottom + 2)
        if k % label_every == 0:
            cv.text(gx, rows_bottom + 8, f"{k * 0.2:.1f}", f.small, style.MUTED, ha="center")

    chip_probe = cv.text(0, 0, "WWW", f.chip, weight="semibold")
    chip_w = cv.width(chip_probe) + 16
    chip_probe.remove()
    bar_h = lay.bar_h
    for i, row in top.iterrows():
        cy = rows_y + (i + 0.5) * lay.row_h
        is_hero = row["id"] == hero["id"]
        weight = "bold" if is_hero else "regular"
        cv.text(rank_r, cy, str(row["rank"]), f.body, style.MUTED, ha="right",
                va="center_baseline")
        name = cv.text(name_x, cy, row["player_name"], f.body, weight=weight,
                       va="center_baseline")
        fit_name(cv, name, chip_r - chip_w - 14 - name_x)
        cv.rbox(chip_r - chip_w, cy - 13, chip_w, 26, 7, fc=style.GRID)
        cv.text(chip_r - chip_w / 2, cy, row["team_code"], f.chip, weight="semibold",
                ha="center", va="center_baseline")
        left = bar_x
        for col, _, color in SEGMENTS:
            seg_w = float(row[col]) * scale
            cv.rbox(left, cy - bar_h / 2, seg_w - 3, bar_h, bar_h / 2, fc=color, z=3)
            left += seg_w
        if is_hero:
            cv.rbox(bar_x - 4, cy - bar_h / 2 - 4, left - bar_x + 5, bar_h + 8, bar_h / 2 + 4,
                    ec=style.TEXT, lw=1.6, z=4)
        cv.text(x + w, cy, f"{row['involvement_p90']:.2f}", f.body, ha="right",
                va="center_baseline", family=style.DISPLAY_FONT,
                weight="bold" if is_hero else "medium")


# ---- role map -------------------------------------------------------------- #
OUTLINE = [pe.withStroke(linewidth=3, foreground=style.BACKGROUND)]
HERO_DOT = 260
HERO_OFFSETS = [(10, 10, "left", "bottom"), (-10, 10, "right", "bottom"),
                (12, 0, "left", "center"), (-12, 0, "right", "center"),
                (10, -10, "left", "top"), (-10, -10, "right", "top")]


def _notable(group: pd.DataFrame, exclude: set[str], k: int) -> pd.DataFrame:
    """k players furthest from the centre in standardised (share, involvement) space,
    with at most ceil(k / 4) + 1 per median zone so labels spread over the map."""
    z = group[["buildup_share", "involvement_p90"]]
    z = (z - z.mean()) / z.std(ddof=0)
    zone = ((group["buildup_share"] >= group["buildup_share"].median()).astype(int) * 2
            + (group["involvement_p90"] >= group["involvement_p90"].median()).astype(int))
    cand = (group.assign(_d=np.hypot(z.iloc[:, 0], z.iloc[:, 1]), _zone=zone)
            [~group["id"].isin(exclude)].sort_values("_d", ascending=False))
    cap = math.ceil(k / 4) + 1
    picked = cand.groupby("_zone", group_keys=False).head(cap).sort_values("_d", ascending=False)
    return picked.head(k)


def _resolve_highlights(group: pd.DataFrame, names: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for name in names:
        try:
            rows.append(find_player(group, name))
        except HeroError as exc:
            print(f"Warning: highlight skipped: {exc}")
    return pd.DataFrame(rows, columns=group.columns)


def _place_hero_label(ax: Axes, hero: pd.Series, group: pd.DataFrame, size: float,
                      avoid: list[Text]) -> Text:
    """Hero label at the candidate offset that stays inside, avoids ``avoid`` and covers
    the fewest dots."""
    renderer = ax.figure.canvas.get_renderer()
    avoid_boxes = [t.get_window_extent(renderer) for t in avoid]
    pts = ax.transData.transform(group[["buildup_share", "involvement_p90"]].to_numpy())
    axbox = ax.get_window_extent(renderer)
    best, best_score = None, None
    for dx, dy, ha, va in HERO_OFFSETS:
        t = ax.annotate(hero["player_name"], (hero["buildup_share"], hero["involvement_p90"]),
                        xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=style.pt(size), color=style.TEXT, fontweight="bold",
                        zorder=7, path_effects=OUTLINE)
        b = t.get_window_extent(renderer).expanded(1.1, 1.3)
        inside = axbox.x0 <= b.x0 and b.x1 <= axbox.x1 and axbox.y0 <= b.y0 and b.y1 <= axbox.y1
        covered = int(((pts[:, 0] >= b.x0) & (pts[:, 0] <= b.x1)
                       & (pts[:, 1] >= b.y0) & (pts[:, 1] <= b.y1)).sum())
        clashes = sum(b.overlaps(a) for a in avoid_boxes)
        score = (not inside, clashes, covered)
        if best_score is None or score < best_score:
            if best is not None:
                best.remove()
            best, best_score = t, score
        else:
            t.remove()
    return best


def _obstacle_points(ax: Axes, boxes: list[Bbox], step: float = 6.0
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Grid of data points filling display boxes, so adjustText steers labels away."""
    pts = []
    for b in boxes:
        xs = np.linspace(b.x0, b.x1, max(2, int(b.width / step) + 1))
        ys = np.linspace(b.y0, b.y1, max(2, int(b.height / step) + 1))
        pts.append(np.array(np.meshgrid(xs, ys)).reshape(2, -1).T)
    data = ax.transData.inverted().transform(np.vstack(pts))
    return data[:, 0], data[:, 1]


def _keep_inside(ax: Axes, texts: list[Text], margin: float = 4.0) -> None:
    """Nudge labels that stick out of the plot area back inside it."""
    renderer = ax.figure.canvas.get_renderer()
    axbox = ax.get_window_extent(renderer)
    inv = ax.transData.inverted()
    for t in texts:
        b = t.get_window_extent(renderer)
        dx = min(0.0, axbox.x1 - margin - b.x1) + max(0.0, axbox.x0 + margin - b.x0)
        dy = min(0.0, axbox.y1 - margin - b.y1) + max(0.0, axbox.y0 + margin - b.y0)
        if dx or dy:
            px, py = ax.transData.transform(t.get_position())
            t.set_position(inv.transform((px + dx, py + dy)))


def _drop_overlaps(renderer, ranked: list[Text], fixed: list[Text]) -> None:  # noqa: ANN001
    """Hide labels (lowest priority last) that still overlap after adjusting."""
    kept = [t.get_window_extent(renderer) for t in fixed]
    for t in ranked:
        box = t.get_window_extent(renderer)
        if any(box.overlaps(k) for k in kept):
            t.set_visible(False)
        else:
            kept.append(box)


def _zones(ax: Axes, mx: float, my: float, f: Fonts) -> list[Text]:
    """Four shaded zones split at the group medians, with corner labels."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    spec = [((x0, my, mx - x0, y1 - my), style.NPXG, 0.07, (0.015, 0.97, "left", "top"),
             "Finishers"),
            ((mx, my, x1 - mx, y1 - my), style.TEXT, 0.035, (0.985, 0.97, "right", "top"),
             "All-round threats"),
            ((mx, y0, x1 - mx, my - y0), style.BUILDUP, 0.08, (0.985, 0.03, "right", "bottom"),
             "Builders"),
            ((x0, y0, mx - x0, my - y0), style.GRID, 0.0, (0.015, 0.03, "left", "bottom"),
             "Peripheral")]
    labels = []
    my_ax = (my - y0) / (y1 - y0)   # median line in axes coordinates
    for (rx, ry, rw, rh), color, alpha, (lx, ly, ha, va), name in spec:
        ax.add_patch(Rectangle((rx, ry), rw, rh, color=color, alpha=alpha, lw=0, zorder=0))
        t = ax.text(lx, ly, name, transform=ax.transAxes, ha=ha, va=va,
                    fontsize=style.pt(f.small), color=style.MUTED, fontweight="semibold",
                    zorder=1)
        # fallback spot: the other end of the same zone, next to the median line
        t.alt_position = (lx, my_ax + 0.03 if va == "top" else my_ax - 0.03,
                          "bottom" if va == "top" else "top")
        labels.append(t)
    return labels


def _move_clashing_captions(renderer, captions: list[Text], hero_text: Text,  # noqa: ANN001
                            hero_dot: Bbox) -> None:
    """If the hero label or dot sits on a zone label, move that label within its zone."""
    hero_boxes = [hero_text.get_window_extent(renderer), hero_dot]
    for t in captions:
        box = t.get_window_extent(renderer)
        if any(box.overlaps(b) for b in hero_boxes):
            ax_x, ax_y, va = t.alt_position
            t.set_position((ax_x, ax_y))
            t.set_va(va)


def draw_rolemap(cv: Canvas, box: Box, group: pd.DataFrame, hero: pd.Series, meta: Meta,
                 f: Fonts) -> None:
    x, y, w, h = box
    title = cv.text(x, y, "Scorer or builder?", f.title, family=style.DISPLAY_FONT,
                    weight="bold")
    note = cv.text(x + w, y + 8, f"All {len(group)} players · dot size = minutes", f.body,
                   style.MUTED, ha="right")
    top = 0.0
    if cv.width(title) + 32 + cv.width(note) > w:   # narrow panel: note below the title
        note.set_position((x, y + 48))
        note.set_ha("left")
        top = 40.0
    cv.text(x, y + 46 + top, "Involvement / 90", f.small, style.MUTED)
    ax = cv.axes_in((x + 44, y + 76 + top, w - 44, h - 76 - 60 - top))
    ax.set_facecolor("none")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=style.pt(f.small), colors=style.MUTED, pad=6)
    gx, gy = group["buildup_share"], group["involvement_p90"]
    ax.set_xlim(-0.02, math.ceil(gx.max() * 10 + 0.2) / 10)
    ax.set_ylim(0, gy.max() * 1.1)
    ax.set_xticks(np.arange(0, ax.get_xlim()[1] + 1e-9, 0.2))
    ax.set_yticks(np.arange(0, ax.get_ylim()[1] + 1e-9, 0.2))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: "" if v == 0 else f"{v:.1f}")
    cv.text(x + w, y + h - 24, "Buildup share", f.small, style.MUTED, ha="right")

    captions = _zones(ax, float(gx.median()), float(gy.median()), f)
    mins = group["time"].astype(float)
    sizes = np.interp(mins, (mins.min(), mins.max()), (16, 70))
    ax.scatter(gx, gy, s=sizes, color=style.MUTED, alpha=0.35, lw=0, zorder=2)

    highlights = _resolve_highlights(group, meta.highlights)
    texts: list[Text] = []
    for _, r in _notable(group, {hero["id"], *highlights["id"]}, meta.n_labels).iterrows():
        texts.append(ax.text(r["buildup_share"], r["involvement_p90"], r["player_name"],
                             fontsize=style.pt(f.small), color=style.TEXT, zorder=5,
                             path_effects=OUTLINE))
    for _, r in highlights.iterrows():
        ax.scatter(r["buildup_share"], r["involvement_p90"], s=90, color=style.TEXT,
                   edgecolor=style.BACKGROUND, lw=1.5, zorder=5)
        texts.append(ax.text(r["buildup_share"], r["involvement_p90"], r["player_name"],
                             fontsize=style.pt(f.small), color=style.TEXT, fontweight="semibold",
                             zorder=5, path_effects=OUTLINE))
    ax.scatter(hero["buildup_share"], hero["involvement_p90"], s=HERO_DOT, color=meta.accent,
               edgecolor=style.TEXT, lw=2.2, zorder=6)

    cv.fig.canvas.draw()
    renderer = cv.renderer
    hx, hy = ax.transData.transform((hero["buildup_share"], hero["involvement_p90"]))
    r_px = math.sqrt(HERO_DOT) / 2 * cv.fig.dpi / 72 * 1.4
    hero_dot = Bbox([[hx - r_px, hy - r_px], [hx + r_px, hy + r_px]])
    hero_dot_box(cv.fig, hero_dot)
    hero_text = _place_hero_label(ax, hero, group, f.body, captions)
    _move_clashing_captions(renderer, captions, hero_text, hero_dot)
    obstacles = [t.get_window_extent(renderer).padded(10) for t in captions]
    obstacles.append(hero_text.get_window_extent(renderer).padded(4))
    obstacles.append(hero_dot)
    ox, oy = _obstacle_points(ax, obstacles)
    _, leaders = adjust_text(texts, ax=ax, x=np.r_[gx.to_numpy(), ox],
                             y=np.r_[gy.to_numpy(), oy], expand=(1.15, 1.35),
                             force_static=(0.3, 0.5), force_text=(0.3, 0.5), iter_lim=1000,
                             arrowprops=dict(arrowstyle="-", color=style.MUTED, lw=0.7))
    _keep_inside(ax, texts)
    n_ext = len(texts) - len(highlights)
    _drop_overlaps(renderer, texts[n_ext:] + texts[:n_ext], [hero_text, *captions])
    for line in leaders:
        patch = getattr(line, "arrow_patch", line)
        owner = getattr(patch, "patchA", None)
        if owner is not None and not owner.get_visible():
            line.set_visible(False)


METHOD_NOTE = ("Per 90 minutes. npxG = non-penalty expected goals. xGBuildup excludes "
               "possessions where the player shot or made the key pass.")


def draw_footer(cv: Canvas, box: Box, meta: Meta, f: Fonts) -> None:
    x, y, w, _ = box
    cv.line(x, y, x + w, y)
    source = "SYNTHETIC SAMPLE DATA" if meta.sample else "Understat"
    cv.text(x, y + 14, f"Data: {source} · as of {meta.as_of:%d.%m.%Y}", f.small, style.MUTED)
    cv.text(x + w, y + 14, meta.handle, f.small, weight="semibold", ha="right")
    lines, size = wrap_lines(cv, METHOD_NOTE, w, f.note, style.BODY_FONT, "regular")
    for i, line in enumerate(lines):
        cv.text(x, y + 44 + i * size * 1.3, line, size, style.MUTED)


def draw_sample_stamp(cv: Canvas, f: Fonts) -> None:
    t = cv.text(cv.W / 2, cv.H / 2, "SAMPLE DATA · NOT REAL", f.stamp, style.TEXT,
                weight="bold", ha="center", va="center", rotation=28, alpha=0.06, zorder=10)
    t.set_gid("sample-stamp")


# --------------------------------------------------------------------------- #
# Quality check: overlapping or clipped text
# --------------------------------------------------------------------------- #
def hero_dot_box(fig: Figure, box: Bbox | None = None) -> Bbox | None:
    """Remember (or return) the hero dot's display box for the layout check."""
    if box is not None:
        fig._hero_dot_box = box  # type: ignore[attr-defined]
    return getattr(fig, "_hero_dot_box", None)


def text_problems(fig: Figure, pad_px: float = 1.0) -> list[str]:
    """Overlapping texts, texts on the hero dot, and texts outside the figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes: list[tuple[str, Bbox]] = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip() or t.get_gid() == "sample-stamp":
            continue
        boxes.append((t.get_text(), t.get_window_extent(renderer)))
    problems = [f"clipped: {s!r}" for s, b in boxes
                if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height]
    for (s1, b1), (s2, b2) in combinations(boxes, 2):
        # line boxes include ascender/descender space; ignore overlaps < 25% of a line
        y_tol = max(pad_px, 0.25 * min(b1.height, b2.height))
        if (min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > pad_px
                and min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > y_tol):
            problems.append(f"overlap: {s1!r} <> {s2!r}")
    dot = hero_dot_box(fig)
    if dot is not None:
        inner = dot.padded(-0.2 * dot.width)   # ignore the anti-aliased rim
        problems += [f"on hero dot: {s!r}" for s, b in boxes if b.overlaps(inner)]
    return problems


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def render(group: pd.DataFrame, hero: pd.Series, kpis: list[Kpi], headline: str,
           meta: Meta, lay: Layout = PORTRAIT) -> Figure:
    style.apply_style()
    w, h = lay.size_px
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    cv = Canvas(fig, lay.size_px)
    f = lay.fonts
    draw_headline(cv, lay.headline, hero, headline, meta, f)
    draw_hero_card(cv, lay.card, group, hero, kpis, lay)
    draw_ranking(cv, lay.ranking, group, hero, meta, lay)
    draw_rolemap(cv, lay.rolemap, group, hero, meta, f)
    draw_footer(cv, lay.footer, meta, f)
    if meta.sample:
        draw_sample_stamp(cv, f)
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
