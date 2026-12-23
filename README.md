# mtg-winpred

How well can you predict who wins a Magic: The Gathering Limited game from the deck, and later from
the opening hand? This project works with the public game data from [17Lands](https://www.17lands.com/)
and is built around honest evaluation: time-ordered splits, uncertainty that respects how the data is
grouped, and code-enforced guards against leakage.

**Status:** complete for one set. Stages 0 to 1 and a game-length study are done; the main results are
below, and the plans for extending it are in [docs/roadmap.md](docs/roadmap.md).

## What I found

Data: one set (the Star Trek set, code `TRK`), best-of-three Traditional Draft, 20,795
games from 3,346 drafts over about four weeks. Models are judged on the last week, with drafts kept whole and
intervals that respect that games within a draft are not independent.

| Question | Result |
|---|---|
| Can the deck list predict who wins? | Barely. A deck-only model beats a constant guess by 0.005 log loss [0.0015, 0.0084], and most of that is play/draw and game number. Once a player-skill proxy is included, the cards add nothing detectable. ([Stage 0](docs/stage0_findings.md)) |
| Do deck-level attributes (curve, types, colours) do better than 341 card indicators? | No. Nothing beats context alone, with intervals around zero. ([Stage 0.5](docs/stage05_findings.md)) |
| Does the opening hand matter? | Yes, mostly through the mulligan count, which improves log loss by 0.012 [0.007, 0.017]. Three lands in the seven is best (68% win rate); two or four give about 64%, five 57%, six 45%. Hand contents add little beyond that. ([Stage 1](docs/stage1_findings.md)) |
| Can a decklist be turned into a win rate by simulating hands and mulligans? | The simulator reproduces held-out mulligan rates (80.9% / 16.9% / 2.2% predicted vs 80.6% / 17.1% / 2.3% observed), but the deck-level estimate does not beat context alone. Decks differ by about a tenth of a point in this respect. |
| Does the deck predict how long a game lasts? | Yes, modestly (about 4% of the variance), and it replicates: expensive, instant- and sorcery-heavy decks play longer; red and white decks play shorter. ([Game length](docs/stage2_findings.md)) |

The recurring lesson is about sample size and effect size. Per-game outcomes are close to coin flips with a
modest tilt, and decks within one set are similar, so deck effects on win rate are too small to resolve with
thousands of games. Game length, a continuous quantity, is where deck differences show up clearly.

![What each block adds](docs/results/skill_study_trk/study_deltas.png)

![Deck features and game length](docs/results/length_drivers_trk/feature_effects_simple.png)

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                      # 40 tests, mostly on synthetic data

# 1. Convert a 17Lands game-data file to a slim Parquet (replace SET and the file name)
python -m mtgwin.prepare --src "game_data_public.SET.TradDraft.csv.gz" \
       --dst data/game.parquet --expansion SET --event-type TradDraft

# 2. Stage 0: deck composition -> win probability
python -m mtgwin.stage0 --parquet data/game.parquet --out results/stage0 --walk-forward 4

# 3. Skill-controlled study (needs the skill-bucket columns)
python -m mtgwin.skill_study --parquet data/game.parquet --out results/skill_study
```

Later stages (card attributes, opening hands, simulation, game length) need extra inputs; commands are in
[docs/usage.md](docs/usage.md).

No data? `python -m mtgwin.synthetic data/syn.csv.gz` generates a synthetic file with a known planted
signal. Details: [docs/usage.md](docs/usage.md).

## Layout

| Path | What it is |
|---|---|
| `mtgwin/prepare.py` | CSV to Parquet (DuckDB), keeping only the columns Stage 0 needs |
| `mtgwin/features.py` | Feature matrices and the leakage guard |
| `mtgwin/splits.py` | Draft-grouped, time-ordered splits and walk-forward folds |
| `mtgwin/models.py` | Baselines, logistic regression, LightGBM |
| `mtgwin/evaluate.py` | Metrics, calibration, clustered bootstrap, plots |
| `mtgwin/diagnostics.py` | Per-card effects with clustered errors; noise and replication checks |
| `mtgwin/card_data.py`, `mtgwin/attributes.py` | Fetch Scryfall card attributes; match names; build deck-level features |
| `mtgwin/hands.py`, `mtgwin/stage1.py` | Opening-hand data (allowed only for Stage 1) and the hand/mulligan study |
| `mtgwin/simulate.py`, `mtgwin/stage1_sim.py` | Opening-hand and mulligan simulator, and the deck-level win estimate built on it |
| `mtgwin/stage2_check.py`, `mtgwin/length_drivers.py` | Game-length feasibility check (length as a target only) and a look at which deck features go with longer or shorter games |
| `mtgwin/stage0.py`, `mtgwin/skill_study.py`, `mtgwin/stage05.py` | The runnable analyses |
| `tests/` | Leakage, split integrity, statistical calibration of the diagnostics, end-to-end runs |
| `docs/` | Findings, roadmap, usage guide, curated results |
| `DATA_DICTIONARY.md` | Column assumptions and how each was verified |

## Data and attribution

Data: [17Lands public datasets](https://www.17lands.com/public_datasets), made available by 17Lands
under the [Creative Commons Attribution 4.0 International License](http://creativecommons.org/licenses/by/4.0/).

This repository contains no raw 17Lands data. The tables and figures under `docs/results/` are
derived from it: filtered to one set and queue, converted to Parquet, modeled, and summarized.
The data was modified in these ways, and 17Lands does not endorse this analysis.

Card attributes (mana value, type, color, rarity, power/toughness) come from [Scryfall](https://scryfall.com/docs/api), fetched on demand by `mtgwin.card_data` and not redistributed here. Scryfall does not endorse this project.

This is an independent research project, not affiliated with or endorsed by 17Lands or Wizards of
the Coast. Magic: The Gathering is a trademark of Wizards of the Coast LLC.

## License

The code is released under the [MIT License](LICENSE). The 17Lands data it analyzes is separate and is
used under CC BY 4.0, as described above.

## Limitations

One set, about four weeks of data, and a contributor population that skews toward stronger players.
The opening-hand columns are read as the seven cards drawn for the final hand; that is inferred from the data
and not confirmed with 17Lands. Game-length results are associations, not causes.
The only skill information in the file is leaky, there is no player ID, and the opponent's deck is
not recorded. See the findings for details.
