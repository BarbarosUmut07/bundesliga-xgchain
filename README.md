# The Hidden Architects: Bundesliga xGChain

Who powers a team's attack *before* the shot and the final pass?

This project takes Understat's player data for the Bundesliga and splits each
midfielder's and forward's attacking involvement into three parts: their own
shots (npxG), their final passes (xA) and their part in the build-up
(xGBuildup). It then renders a two-slide social-media carousel around one
player (the "hero").

| Slide 1: the ranking | Slide 2: scorer or builder? |
|---|---|
| ![Slide 1: top 10 by attacking involvement, Joshua Kimmich highlighted and Harry Kane outlined](output/xgchain_joshua-kimmich-vs-harry-kane_slide1.png) | ![Slide 2: npxG + xA vs xGBuildup per 90, Joshua Kimmich and Harry Kane highlighted](output/xgchain_joshua-kimmich-vs-harry-kane_slide2.png) |

Season shown: **Bundesliga 2025/26, final table** (understat.com has been offline
since November 2026; see [Data](#data)).

---

## Methodology

### Metrics (all per 90 minutes)

For every player, `metric_p90 = metric / minutes * 90`.

| Metric | What it measures |
|---|---|
| **npxG** | Non-penalty expected goals from the player's own shots. |
| **xA** | Expected assists: the xG of shots that came straight from the player's pass. |
| **xGBuildup** | xG of every possession the player was involved in, **excluding** the possessions where they took the shot or played the key pass. |
| **xGChain** | xG of every possession the player was involved in, including their own shots and key passes. |

From these the project derives:

- **Attacking involvement** = npxG/90 + xA/90 + xGBuildup/90. Players are ranked by this.
- **Buildup share** = xGBuildup / (npxG + xA + xGBuildup).
- **Scorer axis** on slide 2 = npxG/90 + xA/90.

Ranks are within the filtered group (ties share the better rank). Every number
on the graphics comes from the processed table
(`data/processed/players_<season>.csv`). Nothing is typed in by hand.

### Who is included

- At least **900 minutes** (a full season; 600 is a sensible value mid-season).
- Position contains **M** or **F** in Understat's notation. Set
  `filters.positions: outfield` in `config.yaml` to include defenders.
- Mid-season transfers are counted once with their full season totals. They
  are shown with the club they last played for, taken from their most recent
  appearance.

For 2025/26 this leaves 179 players.

### Why the three parts are not a decomposition of xGChain

It is tempting to read npxG + xA + xGBuildup as "xGChain split into three",
but the sums don't match, and the graphic never claims they do:

1. **Penalties.** xGChain includes penalty xG; npxG does not.
2. **One possession, one bucket in xGBuildup, but not in npxG/xA.** xGBuildup
   leaves out *the whole possession* when the player shot or made the key pass.
   npxG and xA then count only that player's shot or pass, not the rest of the
   chain.
3. **xA vs xGChain.** xA credits the xG of the shot after a pass. xGChain
   credits the xG of every shot in the possession. In a possession with several
   shots, those two numbers differ.

So attacking involvement is its own, clearly defined sum, and xGChain/90 is
kept alongside it in the processed table for reference. In the 2025/26 data,
attacking involvement is higher than xGChain per 90 for all 179 players
(median difference 0.08; for Kimmich, 1.26 vs 1.10).

### Headline wording

The headline is chosen from the hero's buildup share (e.g. "Most of …" from
60%, "More than half of …" from 50%). If buildup is under a third, it says
whether shots or final passes dominate instead. See `src/insights.py`.

---

## Data

**Data: Understat (via xGTables archive).** All figures are Understat's.

- **Main source:** the Understat archive at
  [xgtables.io](https://www.xgtables.io/understat-data/). It publishes
  Understat's figures for 2017/18 to 2025/26 as CSV files and asks that
  published work credits Understat as the source. The script downloads three
  files per season: `players.csv`, plus `appearances.csv` and `fixtures.csv`
  for each player's last club.
- **Fallback:** understat.com itself (`src/fetch.py`), used automatically if
  the archive can't be reached. You can also use it directly with
  `data.source: understat`.
- **Caching:** one request per file, a descriptive User-Agent, and raw files
  cached in `data/raw/` with the fetch date in the name. A day's cache is
  reused unless you pass `--refresh`.
- **Check:** for 2025/26, each player's season totals in `players.csv` match
  the sum of their match rows in `appearances.csv` exactly. That covers
  minutes, goals, xG, xA, xGChain and xGBuildup for all 499 players.

xGTables is an independent site, not run by or affiliated with Understat. Its
2026/27 data comes from a different provider, may not be collected
automatically, and is **not** used here.

---

## How to run

Tested with Python 3.13.

```bash
git clone https://github.com/BarbarosUmut07/bundesliga-xgchain.git
cd bundesliga-xgchain
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                          # hero from config.yaml (default: Joshua Kimmich)
python main.py --hero "Jonas Hofmann"   # any player in the group
python main.py --top 3                  # slides for the top 3 players in one run
python main.py --hero "Joshua Kimmich" --compare "Harry Kane"   # hero plus a comparison player
python main.py --refresh                # ignore today's cache and download again
python -m pytest                        # offline tests, no network needed
```

Output goes to `output/xgchain_<player>_slide1.png` and `…_slide2.png`, each at
2160×2700 (4:5 at 2× density) plus an SVG. The script also prints the top 10,
the hero's numbers and a layout check that reports any overlapping or clipped
text.

Clear errors instead of empty graphics:

```text
$ python main.py --hero Waldschmidt
ERROR: Gian-Luca Waldschmidt has 633 minutes, below the 900-minute threshold.
$ python main.py --hero Jonas
ERROR: 'Jonas' matches 2 players: Jonas Hofmann, Jonas Föhrenbach. Use the full name.
```

### Configuration (`config.yaml`)

| Key | Meaning |
|---|---|
| `data.season` | Start year of the season (2025 = 2025/26). |
| `data.source` | `xgtables` (archive, falls back to understat.com) or `understat`. |
| `data.stage` | Overline label such as `FINAL`; `null` shows the matchday instead. |
| `filters.min_minutes` | Minutes threshold (900 for a full season). |
| `filters.positions` | `attacking` (M or F) or `outfield` (everyone except goalkeepers). |
| `graphic.hero` | Player name; `null` = the player ranked 1st. |
| `graphic.top_n` | Rows in the slide-1 ranking. |
| `graphic.labels_per_axis` | Slide 2 names the hero, the compare player, and the top N by xGBuildup/90 and by npxG+xA/90 (default 2, so 6 names with a compare player). A name that can't sit beside its dot gets a thin leader line. |
| `graphic.handle` | Handle shown in the footer. |

### Project layout

```text
main.py              CLI: load → filter → rank → render both slides
src/archive.py       xGTables archive download, cache and parsing
src/fetch.py         understat.com download, cache and parsing (fallback)
src/process.py       per-90 metrics, filters, ranking, team codes
src/insights.py      hero lookup, ranks, headline and numbers line
src/plot.py          slide 1 (ranking) and slide 2 (scatter), layout check
src/style.py         colours, fonts, sizes
scripts/build_fonts.py  rebuilds the bundled fonts (see below)
tests/               offline tests with small inline fixtures
```

---

## Design notes

- Light theme (`#FAF8F5`). Body text is at least 28 px and labels at least
  24 px at 1080 px width.
- Segment colours are npxG `#BD3B36`, xA `#C9962E` and xGBuildup `#3F8F86`.
  They were checked for colour-blind separation. The segments always appear in
  the same order, with gaps and a legend, so colour is never the only cue.
- **Fonts:** [Inter](https://github.com/rsms/inter) and
  [Space Grotesk](https://github.com/floriankarsten/space-grotesk), both under
  the SIL Open Font License (licence texts in `assets/fonts/`). matplotlib
  can't turn on OpenType features, so `scripts/build_fonts.py` makes the fonts'
  own tabular digits the default and creates static weights. As the OFL asks
  for modified fonts, it renames the families to **Inter Tab** and
  **Space Grotesk Tab**. The built files are committed, so you only need the
  script to rebuild them.

---

## Credits and licence

- **Data:** [Understat](https://understat.com), via the
  [xGTables archive](https://www.xgtables.io/understat-archive/).
- **Code:** MIT licence (see `LICENSE`), © 2026 Barbaros Umut
  ([@BarbarosUmut07](https://github.com/BarbarosUmut07)).
- **Non-commercial:** this is a personal, non-commercial analysis project. The
  MIT licence covers the code only. The data belongs to Understat; check their
  terms before any commercial use of the data or the graphics.
