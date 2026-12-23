# mtg-winpred

How well can you predict who wins a Magic: The Gathering Limited game from the deck, and later from
the opening hand? This project works with the public game data from [17Lands](https://www.17lands.com/)
and is built around honest evaluation: time-ordered splits, uncertainty that respects how the data is
grouped, and code-enforced guards against leakage.

**Status:** Stage 0 (deck composition only) is done. Stage 0.5 (card-attribute features) is done and null ([findings](docs/stage05_findings.md)). Stage 1 (opening hand and mulligans) is in progress ([findings](docs/stage1_findings.md)).

## Headline finding

On one set's best-of-three draft data (20,795 games, 3,346 drafts), a deck list alone barely beats a
constant guess, and most of the small gain comes from play/draw and game number, not from the cards.
Once a player-skill proxy is included, the deck adds nothing we can detect. Individual cards do have
real effects, but they are small relative to the noise at this sample size.

![What each block adds](docs/results/skill_study_trk/study_deltas.png)

Full write-up: [docs/stage0_findings.md](docs/stage0_findings.md), [docs/stage05_findings.md](docs/stage05_findings.md). Plans: [docs/roadmap.md](docs/roadmap.md).

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                      # 26 tests on synthetic data

# 1. Convert a 17Lands game-data file to a slim Parquet (replace SET and the file name)
python -m mtgwin.prepare --src "game_data_public.SET.TradDraft.csv.gz" \
       --dst data/game.parquet --expansion SET --event-type TradDraft

# 2. Stage 0: deck composition -> win probability
python -m mtgwin.stage0 --parquet data/game.parquet --out results/stage0 --walk-forward 4

# 3. Skill-controlled study (needs the skill-bucket columns)
python -m mtgwin.skill_study --parquet data/game.parquet --out results/skill_study
```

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

One set, a few weeks of data, and a contributor population that skews toward stronger players.
The only skill information in the file is leaky, there is no player ID, and the opponent's deck is
not recorded. See the findings for details.
