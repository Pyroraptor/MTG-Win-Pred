# Roadmap

Goal: given a Magic: The Gathering Limited decklist, estimate its win rate from 17Lands game
data, and understand how much of that is knowable. Each stage must beat the previous one by
more than its uncertainty, or the result is reported as a negative finding.

**Status:** Stage 0 done ([findings](stage0_findings.md)). Stage 0.5 done, a null result ([findings](stage05_findings.md)). Stage 1 is in progress ([checkpoint 1](stage1_findings.md)): the hand model, simulator and deck-level estimate are done (no gain over context; see findings).

## Ground rules for every stage

- **Split by draft and by time.** Test data is strictly later than training data, and no draft
  appears on both sides.
- **Report uncertainty honestly.** Bootstrap over drafts, not games. A gain counts only if its
  interval clearly excludes zero.
- **Guard against leakage in code.** Each stage has an explicit allow-list of input columns,
  enforced by tests. Skill proxies are opt-in and only ever judged by what they add.
- **Check calibration, not just ranking.** A "60%" prediction should win about 60% of the time.
- **Write down what was verified.** `DATA_DICTIONARY.md` records each column assumption and how it was checked.
- **Negative results are results.** If a stage does not help, say so and say why.

## Stage 0.5: make Stage 0 less noisy (cheap, do first)

Stage 0 failed mostly because of too many parameters for too little data. Before adding
modeling complexity, reduce the noise.

- **Card attributes instead of 341 indicators.** Add card type, mana value, color, rarity, and
  similar fields (from a public card database such as Scryfall; check its terms). Build deck-level
  features: creature count, average mana value, curve shape, removal count, land count.
- **Shrinkage across cards.** A hierarchical model that pulls rarely seen cards toward their type.
- **More data.** Other queues or sets, once features are card-agnostic. Premier Draft (best-of-one)
  has many more games, but hand smoothing and a different player population make it a real
  tradeoff, not a free win. Check sizes before committing.
- **Rough scale of the problem.** Split-half correlations suggest the full-data card ranking is
  about a quarter to a third reliable; reaching about 70% would take very roughly 5 to 7 times the
  data (a Spearman-Brown estimate, so treat it as an order of magnitude).

**Outcome:** card attributes did not beat context alone; see [stage05_findings.md](stage05_findings.md). Shrinkage and more data are still untried.

**Done when:** a card-attribute model beats Stage 0 on held-out later drafts by more than its interval, or we conclude it cannot.

## Stage 1: opening hand and mulligans

Mulligans swing win rate enormously (65.0% with none, 50.5% with one, 32.6% with two in the
first file), so the opening hand should carry far more signal than the deck list.

- **Model:** P(win | deck, kept opening hand, mulligan count, play/draw, game number).
- **Deck-level estimate:** average the model over simulated games. P(win | deck) is the sum, over
  mulligan counts m, of P(m | deck) times the expected win probability for hands of that size.
  Sample hands by shuffling the deck; in best-of-three there is no hand smoother (to confirm for the queue used).
- **Mulligans are a selection effect.** Rejected hands are not recorded and players choose which
  cards to bottom (London mulligan). Start by training on zero-mulligan games, then add mulligans
  as a separate piece.
- **What the opening-hand columns hold.** In the first file they always sum to 7, even after
  mulligans, so they appear to be the seven cards drawn for the final hand, including any later
  bottomed. The kept hand (7 minus the mulligan count) cannot be identified. Model the seven cards
  seen plus the mulligan count, and confirm the definition with 17Lands.
- **Validate the simulator first.** Simulated kept hands from real decks must match the real
  land-count distribution before the model's output means anything.
- **Compare against:** Stage 0.5, and a simple sum-of-card-win-rates baseline.

**Done when:** deck-level predictions on held-out later drafts are well calibrated and beat Stage 0.5 by more than the interval.

## Stage 2: game length

`num_turns` is outcome-dependent, so it cannot be a plain input. The legitimate use is a
decomposition: P(win | deck) = sum over turn counts T of P(T | deck) times P(win | deck, hand, T).

- **`num_turns` is settled:** it is a round counter, the round in which the game ended, even if the
  player on the draw did not take that many turns (confirmed by a 17Lands community reply and by
  `scripts/check_turn_counts.py`). On the play, cards drawn are at least `num_turns - 1`; on the draw, at
  least `num_turns - 1` and normally at most `num_turns` before extra-draw effects.
- **Extra draws complicate the simulation.** 48% of on-the-play games drew more cards than the turn
  count implies, and 31.6% of games have tutored cards. Sampling exactly `num_turns - 1` draws would miss
  these, so the simulator needs a model of extra draws (or a restriction to games without them).
- **Whose turn the game ended on** is partly visible on the draw side (draw count of `num_turns` versus
  `num_turns - 1`), but it is tangled with extra draws and is outcome-related, so it must not be a plain input.
- **Known weakness:** game length and cards drawn are not independent (drawing a bomb ends the
  game sooner), so sampling them separately is an approximation. Test whether it helps at all.

## Stage 3 (optional): game as a process

A per-turn hazard model: at each turn, given the cards drawn so far, the chance the game ends in a
win or a loss. This handles the correlation properly but needs to know **when** each card was drawn.
If the data only records which cards were drawn at some point, skip this stage.

## Stage 4 (stretch): two decklists

The data does not record the opponent's deck, so matchup effects cannot be learned from it. A rough
workaround is to score each list against an average opponent and compare on the logit scale
(Bradley-Terry style). That ignores matchup interactions, so it would be labeled a heuristic. A real
answer needs a data source with both decks (for example, tournament results).

## Open questions

- How do early concessions behave, and what exactly do the `tutored_*` columns count?
- How much more data does each queue or set offer, and is pooling sound?
- Is there any clean skill signal? (Rank is empty here; the win-rate bucket leaks.)
- Do card effects transfer across sets once features are card-agnostic?
- Terms of use for the data and any card database before sharing derived results.
