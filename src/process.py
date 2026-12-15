"""Clean the player table, add per-90 metrics, filter and rank."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
PROCESSED_DIR = ROOT / "data" / "processed"

PER90_SOURCES = ["npxG", "xA", "xGBuildup", "xGChain", "xG"]
POSITION_MODES = ("attacking", "outfield")

# Understat team name -> 3-letter code. Covers recent Bundesliga clubs; any club
# missing here falls back to its first three letters (see ``team_code``).
TEAM_CODES: dict[str, str] = {
    "Bayern Munich": "FCB", "Borussia Dortmund": "BVB", "RasenBallsport Leipzig": "RBL",
    "Bayer Leverkusen": "B04", "Eintracht Frankfurt": "SGE", "VfB Stuttgart": "VFB",
    "Wolfsburg": "WOB", "Borussia M.Gladbach": "BMG", "Freiburg": "SCF",
    "Hoffenheim": "TSG", "Werder Bremen": "SVW", "Augsburg": "FCA", "Mainz 05": "M05",
    "Union Berlin": "FCU", "FC Heidenheim": "HDH", "St. Pauli": "STP",
    "Hamburger SV": "HSV", "FC Cologne": "KOE", "Bochum": "BOC", "Holstein Kiel": "KSV",
    "Darmstadt": "D98", "Schalke 04": "S04", "Hertha Berlin": "BSC",
    "Fortuna Duesseldorf": "F95", "Hannover 96": "H96", "Paderborn": "SCP",
    "Elversberg": "SVE", "Kaiserslautern": "FCK", "Karlsruher SC": "KSC", "Nuernberg": "FCN",
}


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Read config.yaml."""
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def team_code(team: str, codes: dict[str, str] = TEAM_CODES) -> str:
    """3-letter code for a club; fallback is the first three letters uppercased."""
    if team in codes:
        return codes[team]
    letters = "".join(ch for ch in team if ch.isalnum())
    return letters[:3].upper()


def unmapped_teams(teams: pd.Series, codes: dict[str, str] = TEAM_CODES) -> list[str]:
    """Clubs that use the fallback code (to be confirmed by a human)."""
    return sorted(set(teams) - set(codes))


def per90(values: pd.Series, minutes: pd.Series) -> pd.Series:
    """metric / minutes * 90; NaN where minutes are 0."""
    mins = minutes.astype(float).where(minutes.astype(float) > 0)
    return values.astype(float) / mins * 90


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-90 columns, involvement and buildup share."""
    out = df.copy()
    for col in PER90_SOURCES:
        out[f"{col}_p90"] = per90(out[col], out["time"])
    out["involvement_p90"] = out["npxG_p90"] + out["xA_p90"] + out["xGBuildup_p90"]
    out["threat_p90"] = out["npxG_p90"] + out["xA_p90"]
    total = out["npxG"] + out["xA"] + out["xGBuildup"]
    out["buildup_share"] = out["xGBuildup"] / total.where(total > 0)
    out["team_code"] = out["team_title"].map(team_code)
    return out


def position_mask(positions: pd.Series, mode: str) -> pd.Series:
    """Understat positions are space-separated codes (e.g. 'F M S', 'D S', 'GK')."""
    if mode not in POSITION_MODES:
        raise ValueError(f"positions must be one of {POSITION_MODES}, got {mode!r}")
    tokens = positions.fillna("").str.split()
    if mode == "attacking":
        return tokens.map(lambda t: "M" in t or "F" in t)
    return tokens.map(lambda t: bool(t) and "GK" not in t)


def filter_players(df: pd.DataFrame, min_minutes: int, positions: str) -> pd.DataFrame:
    """Players with at least ``min_minutes`` in the chosen position group."""
    keep = (df["time"].astype(float) >= min_minutes) & position_mask(df["position"], positions)
    return df.loc[keep].copy()


def rank_players(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by involvement_p90 (desc) and add a 1-based ``rank`` column.

    Ties share the best rank; the display order breaks ties by name.
    """
    out = df.sort_values(["involvement_p90", "player_name"], ascending=[False, True])
    out["rank"] = out["involvement_p90"].rank(method="min", ascending=False).astype(int)
    return out.reset_index(drop=True)


def build_table(players: pd.DataFrame, min_minutes: int, positions: str) -> pd.DataFrame:
    """Full pipeline: metrics -> filter -> rank."""
    return rank_players(filter_players(add_metrics(players), min_minutes, positions))


def save_table(df: pd.DataFrame, season: int, sample: bool = False,
               out_dir: Path = PROCESSED_DIR) -> Path:
    """Write the processed table to CSV and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"players_{season}{'_sample' if sample else ''}.csv"
    df.to_csv(path, index=False, float_format="%.4f")
    return path
