# Usage guide

Given a 17Lands best-of-three game record, predict whether the player wins using
**only what is known at deck-building time**: the 40-card deck (copies of each
card) plus a little context (game number, on the play/draw, rank). Nothing from
inside the game goes in. That makes Stage 0 the baseline that later stages
(opening-hand model, simulated games) have to beat.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                      # 26 tests on synthetic data, ~10 seconds

# 1. Convert one set's game-data file to a slim Parquet (streams; handles wide files)
python -m mtgwin.prepare --src "game_data_public.SET.TradDraft.csv.gz" \
       --dst data/game.parquet --expansion SET --event-type TradDraft

# 2. Train, evaluate, write results
python -m mtgwin.stage0 --parquet data/game.parquet --out results/stage0 --walk-forward 4
```

Replace `SET` with your set code. The file name and `event_type` value vary, so
check the real values in your file. To try the pipeline without real data:
`python -m mtgwin.synthetic data/syn.csv.gz`, then run the same two commands.

**Before running on real data**, open `DATA_DICTIONARY.md` and `mtgwin/config.py`
and confirm the column names. `prepare` stops with a clear message if a required
column is missing.

## What it does

| Step | File | Notes |
|---|---|---|
| Prepare | `mtgwin/prepare.py` | DuckDB: CSV to Parquet, keeping identifiers, context, label, and `deck_*` counts only |
| Features | `mtgwin/features.py` | Sparse card-count matrix + context; an allow-list guard raises `LeakageError` if an in-game column (`opening_hand_*`, `drawn_*`, `num_turns`, `won`, ...) reaches the model |
| Splits | `mtgwin/splits.py` | Whole drafts, ordered by start time: train, then validation, then test. Optional walk-forward folds |
| Models | `mtgwin/models.py` | Overall win rate, color-pair win rate (shrunk), L2 logistic regression, LightGBM with early stopping |
| Evaluation | `mtgwin/evaluate.py` | Log loss, Brier, AUC, calibration, weekly drift, deck-level view, draft-clustered bootstrap |

## Outputs (`results/stage0/`)

- `summary.md`: the headline tables (start here)
- `metrics.csv`: validation and test metrics for each model
- `log_loss_deltas.csv`: log-loss differences with 95% intervals from a bootstrap that resamples whole drafts
- `calibration.png`, `calibration_*.csv`: does "60%" win 60% of the time?
- `weekly_log_loss.png/.csv`: held-out log loss by week, a drift check
- `deck_level_summary.csv`, `decks_*.csv`, `deck_quantiles_*.csv`: games aggregated to decks
- `logreg_coefficients.csv`, `lightgbm_importance.csv`: sanity-check that the learned cards make sense to a player
- `walk_forward_metrics.csv`: if `--walk-forward K` is used

## Design decisions worth knowing

- **Why split by draft.** Games from one draft share a deck and a player. A random row split would put the same deck on both sides and flatter every score.
- **Why time-ordered.** Metagames shift with new cards, bans, and player adaptation. Testing on later drafts measures what you actually care about: performance on decks the model has not seen, in a later period.
- **Why clustered intervals.** Games within a draft are not independent. The bootstrap resamples drafts, so the intervals are not overconfident.
- **Deck-level noise.** A deck's observed win rate over ~10 to 20 games is noisy even if the model is perfect. Expect modest deck-level correlations and read the quantile tables.
- **`user_game_win_rate_bucket`** (if your file has it) is deliberately not used; it probably includes the outcome of the very game being predicted.
- **Population.** 17Lands users skew toward stronger players. Results describe that population, not the general player base.
- **No player id.** The same player can appear in train and test. Time ordering reduces this but cannot remove it.

## What the synthetic test shows (and does not)

The synthetic generator plants a known signal (card strengths, one synergy, a land-count
sweet spot, drafter skill, mid-period drift) and includes the leaky in-game columns on
purpose. Tests confirm that the pipeline recovers a clear improvement over the baseline,
that a model trained on shuffled labels scores at chance, that no in-game column reaches
the features, and that splits never mix drafts or look into the future. Synthetic results
say nothing about how strong the real signal is; on real Limited data expect it to be modest.

## Skill-controlled study (`mtgwin/skill_study.py`)

When the file has `user_game_win_rate_bucket` (and `user_n_games_bucket`), this study asks whether the cards matter once skill is accounted for:

```bash
python -m mtgwin.skill_study --parquet data/game.parquet --out results/skill_study
```

- Compares six feature sets (context, skill, skill+context, deck, deck+context, deck+skill+context) with logistic regression and LightGBM.
- Judges the deck by what it *adds* on top of skill + context. A leaky skill proxy inflates both sides about equally, so the difference is more trustworthy than either score.
- Repeats everything on high-volume players (default 100+ games), where one game barely moves the bucket.
- Per-card effects with draft-clustered standard errors; checks whether the z-score spread exceeds what noise would give (about 1), and whether card rankings replicate across random halves of the drafts (`mtgwin/diagnostics.py`).
- The skill columns pass the leak guard only when opted in (`allow_skill=True`); Stage 0 never uses them.

## What comes next

See [roadmap.md](roadmap.md). Results from the first real run are in [stage0_findings.md](stage0_findings.md).

## Later stages: commands

These need card attributes and, for some, the raw file. Card attributes come from Scryfall
(`mtgwin.card_data`, about five requests for a set); keep the output out of version control and see Scryfall's
terms. Replace `SET` and the file name.

```bash
# Card attributes for the cards in your Parquet (Scryfall)
python -m mtgwin.card_data --parquet data/game.parquet --out data/card_attributes.csv

# Stage 0.5: deck-level attribute features
python -m mtgwin.stage05 --parquet data/game.parquet --attributes data/card_attributes.csv --out results/stage05

# Stage 1: opening hands and mulligans
python -m mtgwin.hands --src "game_data_public.SET.TradDraft.csv.gz" --dst data/hands.parquet \
       --expansion SET --event-type TradDraft
python -m mtgwin.stage1 --parquet data/game.parquet --hands data/hands.parquet \
       --attributes data/card_attributes.csv --out results/stage1
python -m mtgwin.stage1_sim --parquet data/game.parquet --hands data/hands.parquet \
       --attributes data/card_attributes.csv --out results/stage1_sim          # add --hand-features lands for lands only

# Game length (num_turns is read from the raw file, as a target only)
python -m mtgwin.stage2_check --src "game_data_public.SET.TradDraft.csv.gz" --expansion SET --event-type TradDraft \
       --parquet data/game.parquet --hands data/hands.parquet --attributes data/card_attributes.csv --out results/stage2_check
python -m mtgwin.length_drivers --src "game_data_public.SET.TradDraft.csv.gz" --expansion SET --event-type TradDraft \
       --parquet data/game.parquet --attributes data/card_attributes.csv --out results/length_drivers
```
