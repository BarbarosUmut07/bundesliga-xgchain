"""Download Inter and Space Grotesk (SIL OFL) and prepare them for matplotlib.

Matplotlib cannot switch on OpenType features or pick weights from variable
fonts, so this script:

1. downloads Inter (static TTFs from the official release) and Space Grotesk
   (variable font from Google Fonts),
2. creates static Medium/Bold instances of Space Grotesk,
3. builds the fonts' own tabular figures (``tnum``) into the default digits, so
   numbers line up in columns,
4. renames the modified families to "Inter Tab" / "Space Grotesk Tab", as the
   OFL recommends for modified versions.

Run once: ``python scripts/build_fonts.py``. Output goes to ``assets/fonts/``.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import requests
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

OUT = Path(__file__).resolve().parent.parent / "assets" / "fonts"
INTER_ZIP = "https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip"
SG_BASE = "https://raw.githubusercontent.com/google/fonts/main/ofl/spacegrotesk/"
SG_VARIABLE = SG_BASE + "SpaceGrotesk%5Bwght%5D.ttf"
INTER_WEIGHTS = ["Regular", "Medium", "SemiBold", "Bold"]
SG_WEIGHTS = {"Medium": 500, "Bold": 700}


def _get(url: str) -> bytes:
    res = requests.get(url, timeout=120)
    res.raise_for_status()
    return res.content


DIGITS = range(0x30, 0x3A)  # only 0-9: other tnum glyphs (hyphen, colon...) stay proportional


def bake_tabular_figures(font: TTFont) -> int:
    """Point the digits 0-9 at the glyphs the font's ``tnum`` feature substitutes."""
    gsub = font["GSUB"].table
    lookups = {i for rec in gsub.FeatureList.FeatureRecord if rec.FeatureTag == "tnum"
               for i in rec.Feature.LookupListIndex}
    mapping: dict[str, str] = {}
    for idx in lookups:
        for sub in gsub.LookupList.Lookup[idx].SubTable:
            sub = getattr(sub, "ExtSubTable", sub)
            mapping.update(getattr(sub, "mapping", {}) or {})
    changed = 0
    for table in font["cmap"].tables:
        for code, glyph in list(table.cmap.items()):
            if code in DIGITS and glyph in mapping:
                table.cmap[code] = mapping[glyph]
                changed += 1
    return changed


def rename_family(font: TTFont, old: str, new: str) -> None:
    """Rename the family in all name records (PostScript names without spaces)."""
    old_ps, new_ps = old.replace(" ", ""), new.replace(" ", "")
    for rec in font["name"].names:
        text = rec.toUnicode()
        text = text.replace(old_ps, new_ps) if rec.nameID == 6 else text.replace(old, new)
        rec.string = text


def save_font(font: TTFont, family: str, weight: str, old_family: str) -> Path:
    n = bake_tabular_figures(font)
    rename_family(font, old_family, family)
    path = OUT / f"{family.replace(' ', '')}-{weight}.ttf"
    font.save(path)
    print(f"{path.name}: {n} cmap entries switched to tabular figures")
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(_get(INTER_ZIP))) as zf:
        (OUT / "OFL-Inter.txt").write_bytes(zf.read("LICENSE.txt"))
        for w in INTER_WEIGHTS:
            font = TTFont(io.BytesIO(zf.read(f"extras/ttf/Inter-{w}.ttf")))
            save_font(font, "Inter Tab", w, "Inter")
    (OUT / "OFL-SpaceGrotesk.txt").write_bytes(_get(SG_BASE + "OFL.txt"))
    variable = _get(SG_VARIABLE)
    for name, wght in SG_WEIGHTS.items():
        font = instantiateVariableFont(TTFont(io.BytesIO(variable)), {"wght": wght},
                                       updateFontNames=True)
        font["OS/2"].usWeightClass = wght
        save_font(font, "Space Grotesk Tab", name, "Space Grotesk")


if __name__ == "__main__":
    main()
