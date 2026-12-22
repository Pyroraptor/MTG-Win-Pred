# Stage 0 findings: how much does a deck list tell you about winning?

**Short answer, for one set and one queue: very little, and mostly not through the cards.**
A model that sees only the 40-card deck and a few context fields barely beats a constant
guess. Most of that small gain comes from play/draw and game number, not from the cards.
Once a player-skill proxy is added, the deck contributes nothing we can detect. Individual
cards do have real effects, but they are small relative to the noise in 3,346 drafts.

Everything here comes from one run on one set. Treat it as a careful first look, not a final answer.

## Question

Given a Magic: The Gathering Limited deck (copies of each card), plus information available
when the game starts, how well can we predict whether the player wins that game?

Stage 0 deliberately uses only deck-building-time information, so it is the baseline that
later stages (opening hand, simulated games) must beat. See [roadmap.md](roadmap.md).

## Data

17Lands public game data for one set (code `TRK`), Traditional Draft (best-of-three) queue, used under
the [CC BY 4.0 license](http://creativecommons.org/licenses/by/4.0/) (see the README for attribution and
a note on modifications). The data itself is not in this repository.

| | |
|---|---|
| Games / drafts / cards | 20,795 / 3,346 / 341 |
| Draft dates | 2026-11-10 to 2026-12-05 (about 3.5 weeks) |
| Overall win rate | 61.9% (17Lands contributors are not a random sample of players) |
| Split (by draft, in time order) | train 14,560 / validation 3,100 / test 3,135 games |

Facts about the file that shaped the analysis (details in [../DATA_DICTIONARY.md](../DATA_DICTIONARY.md)):

- `rank` and `opp_rank` are empty in this file, and there are no opponent skill columns.
- The only skill information is `user_game_win_rate_bucket` and `user_n_games_bucket`.
  Those look **leaky**: the 26 games at win-rate bucket 0.00 among 1-game players all lost,
  and all 30 games with a missing win-rate bucket were wins. The buckets evidently include
  the game being predicted, at least for low-volume players.
- The test set is the last 15% of drafts, which in practice is about one week (3,061 of its
  3,135 games fall in the week starting Nov 30).

## Method

- **Features (Stage 0):** copies of each card in the deck, total deck size, game number
  (1, 2, 3), on the play or draw. Nothing from inside the game. A guard raises an error if an
  in-game column (opening hand, drawn cards, turns, outcome) reaches the model, and tests enforce it.
- **Splits:** whole drafts, ordered by start time. Games within a draft share a deck and a
  player, so a random row split would put the same deck on both sides.
- **Models:** overall win rate, color-pair win rate (shrunk), L2 logistic regression, LightGBM.
- **Uncertainty:** 95% intervals from a bootstrap that resamples drafts, not games.
- **Skill study:** the skill proxy is used only in a separate, clearly labeled study, which
  judges the deck by what it *adds* on top of skill and context, and repeats everything on
  players with 100+ games, where one game barely moves their bucket.

## Results

### 1. Deck-only models barely beat the baseline

| model | log loss | AUC |
|---|---|---|
| Overall win rate | 0.6628 | n/a |
| Color-pair win rate | 0.6629 | 0.506 |
| Logistic regression | 0.6601 | 0.541 |
| LightGBM | 0.6579 | 0.552 |

LightGBM improves on the baseline by 0.0049 log loss (95% interval 0.0015 to 0.0084). Logistic
regression's interval touches zero. Color pair adds nothing. Calibration is fine, but only because
the predictions stay close to the base rate. Four walk-forward folds show the same direction
with even smaller gains (LightGBM 0.6633 vs 0.6659 for the baseline).

![Calibration on held-out later drafts](results/stage0_trk/calibration.png)

### 2. Most of that gain is context, not cards

| features | logreg log loss | LightGBM log loss |
|---|---|---|
| none (baseline) | 0.6628 | 0.6628 |
| context only (play/draw, game number) | 0.6618 | 0.6587 |
| cards only | 0.6613 | 0.6600 |
| cards + context | 0.6601 | 0.6579 |

Play/draw and game number alone capture about 0.0041 of LightGBM's 0.0049 gain. Adding the cards
on top of context improves log loss by about 0.0008, and the interval includes zero. On the
play, players win 63.3% of games versus 60.6% on the draw; game 3 is lower (59.0%) than games 1
and 2 (62.2%, 62.7%).

### 3. The skill proxy is strong, but it leaks

On all players, adding the skill proxy improves log loss by 0.015 to 0.020 (AUC about 0.60).
Restricted to players with 100+ games, where leakage is small, the improvement shrinks to
0.003 to 0.005 (AUC about 0.57). Some of that shrinkage is range restriction, since high-volume
players vary less in skill, so we cannot attribute all of it to leakage. The takeaway is that
skill matters, but we cannot measure how much from this file.

### 4. Given skill, the deck adds nothing detectable

![What each block adds](results/skill_study_trk/study_deltas.png)

Adding cards to skill + context changes log loss by -0.0010 (logistic regression) and -0.0008
(LightGBM) for players with 100+ games, with both intervals spanning zero. On all players, logistic regression gets
*worse* with cards (+0.0066), a sign of overfitting 341 sparse columns.

### 5. Cards have real effects, but they are small and hard to estimate

For each card, we estimated the change in win probability when it is in the deck, with
draft-clustered standard errors. If no card mattered, the z-scores would have a spread near 1
and about 4.6% would exceed |2|.

| population | adjustment | z spread | share beyond abs(z) 2 | split-half rank correlation |
|---|---|---|---|---|
| all players | none | 1.61 | 21.7% | 0.38 |
| all players | skill-adjusted | 1.26 | 12.1% | 0.19 |
| 100+ games | none | 1.33 | 12.7% | 0.22 |
| 100+ games | skill-adjusted | 1.22 | 10.1% | 0.14 |

Two readings follow. First, the spread is above 1 and card rankings replicate across random
halves of the drafts, so card effects are real, or at least not pure noise. (Cards also come
in correlated bundles, so some of this is color and archetype, not individual card power.)
Second, skill adjustment roughly halves the apparent effects, which shows how much skill
confounds raw card win rates. The split-half correlations imply the full-data card ranking has
only roughly a quarter to a third reliability, so the top and bottom of the coefficient lists are partly
real and mostly noise. The largest adjusted effects are around 3 to 5 percentage points.

## Interpretation (my reading, not established fact)

- Deck contents carry a weak signal in this data, and with about 3,300 drafts we cannot estimate
  it well. The bottleneck is sample size, not model choice.
- Player skill and in-game luck very likely dominate deck quality at this level. We could not
  measure skill cleanly, which makes everything else noisier.
- Opening-hand information should carry far more signal than deck contents: in this file, win
  rate is 65.0% with no mulligans, 50.5% with one, and 32.6% with two. That motivates Stage 1.

## Limitations

- One set, one queue, about 3.5 weeks, and a test period of about one week.
- 17Lands contributors skew toward stronger, more engaged players. Results describe that
  population, not Magic players in general.
- The skill proxy leaks, there is no player ID (the same player can appear in train and test),
  and the opponent is unobserved.
- The per-card analysis is marginal: each card is tested separately, so color and archetype
  bundling is not separated from individual card power.
- A few column meanings are still assumptions (see the data dictionary), such as what the
  `tutored_*` columns cover. `num_turns` is now verified as a round counter.

## What I would do differently

- Drop the 341 sparse card indicators in favor of card attributes (type, mana value, color) and
  deck-level features, which should have much higher signal per parameter.
- Pool more games (other queues or sets) once features are card-agnostic.
- Treat the skill proxy as a nuisance control from the start, never as a headline feature.
