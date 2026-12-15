"""Colours, fonts and matplotlib rcParams for the dark 'data card' design."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
# Both families carry tabular figures by default (see scripts/build_fonts.py).
BODY_FONT = "Inter Tab"
DISPLAY_FONT = "Space Grotesk Tab"

BACKGROUND = "#0E1621"
CARD = "#172230"
GRID = "#26344A"          # gridlines, tracks, chips
TEXT = "#F2F4F7"
MUTED = "#8B97A6"
NPXG = "#FF6B4A"          # coral
XA = "#FFC145"            # amber
BUILDUP = "#3DD6C4"       # teal
ON_SEGMENT = BACKGROUND   # text drawn on top of a coloured segment (>= 6.4:1 on all three)
DEFAULT_ACCENT = BUILDUP

PX_TO_PT = 72 / 100       # figures are built at 100 dpi, so 1 px = 0.72 pt


def pt(px: float) -> float:
    """Font size in points for a size given in pixels (at 1x export)."""
    return px * PX_TO_PT


def register_fonts(font_dir: Path = FONT_DIR) -> list[str]:
    """Register every .ttf in ``font_dir`` with matplotlib and return the file names."""
    files = sorted(font_dir.glob("*.ttf"))
    if not files:
        raise FileNotFoundError(f"No .ttf fonts in {font_dir}; run scripts/build_fonts.py")
    for path in files:
        font_manager.fontManager.addfont(str(path))
    return [p.name for p in files]


def apply_style() -> None:
    """Register fonts and set global rcParams."""
    register_fonts()
    mpl.rcParams.update(
        {
            "font.family": BODY_FONT,
            "text.color": TEXT,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "svg.fonttype": "none",  # keep text as text in SVG exports
        }
    )
