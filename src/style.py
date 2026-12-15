"""Colours, fonts and matplotlib rcParams for the graphic."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
FONT_FAMILY = "Barlow"

BACKGROUND = "#F4F4F4"
TEXT = "#1A1A2E"
DEFAULT_ACCENT = "#9B1B30"
GREY_DARK = "#8A8D93"
GREY_LIGHT = "#D3D5D9"
NAVY = TEXT  # npxG segment colour


def register_fonts(font_dir: Path = FONT_DIR) -> list[str]:
    """Register every .ttf in ``font_dir`` with matplotlib and return the file names."""
    files = sorted(font_dir.glob("*.ttf"))
    if not files:
        raise FileNotFoundError(f"No .ttf fonts found in {font_dir}")
    for path in files:
        font_manager.fontManager.addfont(str(path))
    return [p.name for p in files]


def apply_style() -> None:
    """Register fonts and set global rcParams."""
    register_fonts()
    mpl.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.size": 11,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": GREY_DARK,
            "ytick.color": GREY_DARK,
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "svg.fonttype": "none",  # keep text as text in SVG exports
        }
    )
