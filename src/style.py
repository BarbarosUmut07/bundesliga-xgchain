"""Colours, fonts and matplotlib rcParams for the light, calm carousel design."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
# Both families carry tabular figures by default (see scripts/build_fonts.py).
BODY_FONT = "Inter Tab"
DISPLAY_FONT = "Space Grotesk Tab"

BACKGROUND = "#FAF8F5"
TEXT = "#1F2933"          # 13.9:1 on the background
MUTED = "#6B7280"         # 4.6:1 on the background; never used on the grid colour
GRID = "#E7E5E4"          # gridlines and team-code chips (chip text uses TEXT)
NPXG = "#D1664D"
XA = "#C9962E"
BUILDUP = "#3F8F86"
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
