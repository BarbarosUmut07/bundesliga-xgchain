"""Synthetic league data for development while Understat is unavailable.

Everything here is FAKE: invented players on 18 invented teams (NATO alphabet
names), with random but plausible numbers. It mirrors the shape of Understat's
``getLeagueData`` JSON (string-typed fields) so the real pipeline can run on it.
Never publish a graphic made from this data.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import Any

SAMPLE_TEAMS = [
    "Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India",
    "Juliett", "Kilo", "Lima", "Mike", "November", "Oscar", "Papa", "Quebec", "Romeo",
]
FIRST_NAMES = ["Alex", "Ben", "Jo", "Kai", "Luca", "Max", "Noah", "Tim", "Leon", "Jan",
               "Maximilian-Alexander", "Ole", "Finn", "Elias", "Paul"]
SYLLABLES = ["ka", "ro", "vel", "tan", "mer", "lin", "dor", "sa", "bek", "ul", "zen", "ha",
             "nis", "tro", "gal", "wen", "fi", "ost"]

# (position string, share of squad, npxG/90, xA/90, xGBuildup/90) - rough means
ROLE_PROFILES = [
    ("GK", 0.08, 0.00, 0.00, 0.03),
    ("D S", 0.30, 0.04, 0.05, 0.22),
    ("D M S", 0.07, 0.06, 0.10, 0.30),
    ("M S", 0.25, 0.10, 0.12, 0.30),
    ("F M S", 0.12, 0.25, 0.18, 0.20),
    ("F S", 0.18, 0.38, 0.10, 0.12),
]


def _name(rng: random.Random) -> str:
    surname = "".join(rng.choice(SYLLABLES) for _ in range(rng.choice([1, 2, 2, 3, 4])))
    return f"{rng.choice(FIRST_NAMES)} {surname.capitalize()}"


def _role(rng: random.Random) -> tuple[str, float, float, float]:
    r, acc = rng.random(), 0.0
    for pos, share, npxg, xa, bu in ROLE_PROFILES:
        acc += share
        if r <= acc:
            return pos, npxg, xa, bu
    return ROLE_PROFILES[-1][0], *ROLE_PROFILES[-1][2:]


def _player(pid: int, team: str, rng: random.Random, max_minutes: int) -> dict[str, str]:
    pos, npxg_m, xa_m, bu_m = _role(rng)
    minutes = int(rng.triangular(0, max_minutes, max_minutes * 0.7))
    nineties = minutes / 90
    jitter = lambda m: max(0.0, rng.gauss(m, m * 0.45))  # noqa: E731
    npxg, xa, buildup = (jitter(m) * nineties for m in (npxg_m, xa_m, bu_m))
    pens = rng.choice([0, 0, 0, 0, 1]) if pos.startswith("F") else 0
    xg = npxg + 0.76 * pens
    chain = (npxg + xa) * rng.uniform(1.05, 1.35) + buildup
    goals = max(0, round(rng.gauss(xg, xg ** 0.5 + 0.1)))
    return {
        "id": str(900000 + pid), "player_name": _name(rng), "team_title": team,
        "position": pos, "games": str(max(1, round(minutes / 75))), "time": str(minutes),
        "goals": str(goals), "npg": str(max(0, goals - pens)), "xG": f"{xg:.6f}",
        "npxG": f"{npxg:.6f}", "assists": str(max(0, round(rng.gauss(xa, xa ** 0.5 + 0.1)))),
        "xA": f"{xa:.6f}", "shots": str(round(npxg / 0.11)), "key_passes": str(round(xa / 0.09)),
        "xGChain": f"{chain:.6f}", "xGBuildup": f"{buildup:.6f}",
        "yellow_cards": "0", "red_cards": "0",
    }


def make_sample_league(seed: int = 7, matchday: int = 14, squad: int = 24) -> dict[str, Any]:
    """Fake league payload shaped like Understat's getLeagueData response."""
    rng = random.Random(seed)
    players = [
        _player(i * squad + j, team, rng, matchday * 90)
        for i, team in enumerate(SAMPLE_TEAMS) for j in range(squad)
    ]
    # one mid-season transfer, to exercise the combined team string
    players[5]["team_title"] = f"{SAMPLE_TEAMS[0]},{SAMPLE_TEAMS[1]}"
    teams = {str(i): {"title": t, "history": [{}] * matchday} for i, t in enumerate(SAMPLE_TEAMS)}
    start = datetime(2026, 8, 28, 20, 30)
    dates = [{"isResult": k < matchday, "datetime": f"{start + timedelta(weeks=k):%Y-%m-%d %H:%M:%S}"}
             for k in range(matchday + 1)]
    return {"teams": teams, "players": players, "dates": dates, "sample": True}
