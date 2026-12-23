# Stage 2 feasibility check: can the deck predict game length?

**Result:** yes, modestly, and detectably. This is the first deck-level effect in the project that clears
its noise. But it explains about 4% of the variance in length, and turning that into better win prediction
looks unlikely to pay.

`num_turns` is a round counter (mean 8.7, standard deviation 2.6 in this file). It is an outcome of the game,
so it is only ever a target here. Same draft-grouped time split as before; test = the last week (3,135 games).
Full tables: [results](results/stage2_check_trk/stage2_check.md).

## A. Predicting game length

| features | R² (ridge) | R² (LightGBM) |
|---|---|---|
| context (play/draw, game number) | -0.0003 | 0.0001 |
| deck attributes + context | 0.028 | 0.027 |
| deck card counts + context | 0.043 | 0.035 |
| opening hand + mulligans + context | 0.031 | 0.041 |

- Play/draw and game number explain essentially none of the length.
- Deck features beat context-only by a clear margin: for deck card counts, the MSE difference is -0.279
  [-0.374, -0.184] (ridge), about an 0.055 drop in RMSE (2.543 to 2.488 turns).
- The opening hand and mulligans also explain about 3 to 4%. Adding deck attributes on top of the hand
  does not help (intervals include zero).
- Nothing here tells us which cards or features drive it; that would take a further look at the coefficients.

## B. Would knowing the length help predict wins? (upper bound)

Win rate by length: 57.7% for games ending by round 4, 64 to 65% for rounds 5 to 7, falling steadily to 56.9% for
12 or more. Length carries some signal, but modest.

Adding the exact length (which we would never know in advance) to the win models, test log loss difference:

| base features | logistic | LightGBM |
|---|---|---|
| context | -0.0010 [-0.0028, +0.0006] | -0.0025 [-0.0054, +0.0016] |
| deck + context | -0.0006 [-0.0018, +0.0006] | -0.0086 [-0.0126, -0.0049] |
| hand + context | -0.0006 [-0.0021, +0.0008] | -0.0119 [-0.0163, -0.0072] |

- With a logistic model, even exact length helps by under 0.001, inside the noise.
- LightGBM finds a real interaction: once length is known, deck and hand features become informative. That
  is the structure the decomposition P(win | deck) = sum over T of P(T | deck) * P(win | deck, hand, T) relies on.
- These are oracle numbers. We only have a noisy prediction of T, with R² of about 0.04. As a rough guess
  (not computed), the achievable share of the 0.009 to 0.012 gain would be a few percent of it, which is below
  what 3,000 test games can resolve.

## What this means

- Your expectation holds for win prediction. The Stage 2 decomposition would be limited by how little of
  length we can predict, and by the unmodeled in-game tempo you described.
- As a standalone result, deck-to-length is real and worth reporting.

## Options

1. Run the plug-in decomposition anyway: predict a length distribution per deck, average a win model over it, and
   test it against hand+context. A direct answer, probably null.
2. Look at which deck features drive game length (a short interpretive follow-up and a nice figure).
3. Wrap up and write the project summary.

---

# What goes with game length?

Descriptive follow-up on all 20,795 games, with draft-clustered intervals. These are associations: archetypes
bundle features together, and we never see the opposing deck. Full tables and figures:
[results](results/length_drivers_trk/length_drivers.md).

![Nine deck features and game length](results/length_drivers_trk/feature_effects_simple.png)

Definitions: *average mana value* is the mean over the deck's nonland cards; *lands* includes non-basic lands;
*instants + sorceries* is a count of those cards; *colour cards* are nonland cards containing that colour (a
two-colour card counts in both); *concentration in main colour* is the largest colour's share of all colour
counts. The squares are each feature's effect on its own; the circles hold the other eight fixed. All 33
deck-level features, including overlapping ones, are in the
[full figure](results/length_drivers_trk/feature_effects.png).

**Reading the two views together.** On its own, blue looks like it lengthens games (+0.27 turns per SD). With the
others held fixed it is about zero (-0.03), as are black and green: blue decks run more instants, sorceries and
expensive cards, and those carry the effect. What survives is instants and sorceries (+0.20), average mana
value (+0.16, about half of its solo effect), red (-0.37) and white (-0.15) cards, and a small
negative for concentration in one colour (-0.07). Lands (+0.04, interval touching zero) mostly vanish. Colour
counts share a nearly fixed total, so their held-fixed effects mean "more of this colour instead of the average
of the others" and have wide intervals; read them as rough.

**The pattern is the old aggro-versus-control split.** Per +1 standard deviation of the feature:

- **Shorter games:** more red cards (-0.32 turns), more two-drops (-0.24), a more concentrated main colour
  (-0.22), more creatures (-0.18), more white cards (-0.17).
- **Longer games:** higher average mana value (+0.32), more six-plus drops (+0.30), more blue cards
  (+0.27), higher average toughness (+0.24), more non-creature spells (+0.19), more lands (+0.15).
- **Replicates:** estimates from the earlier 70% of drafts and the later 30% correlate at 0.97 across the 33
  features, with the same sign for 94% of them.
- **Joint model** (11 interpretable features, holding the others fixed): average mana value (+0.28),
  non-creature spells (+0.22), artifacts (+0.12), concentration in one colour (-0.10) and land count (+0.09) keep
  clear effects; the number of colours does not. Several features are strongly collinear, so single
  coefficients in this model should not be over-read.

The magnitudes are small in absolute terms (a deck one standard deviation more expensive plays about a third
of a turn longer), which is why the whole deck explains only about 4% of the variance in length.

## Per-card effects

Each card's effect is the difference in mean game length with versus without it in the deck.

![Ten cards each way](results/length_drivers_trk/card_effects_extremes.png)

- **The card ranking is real and replicates.** The spread of card z-scores is 4.4 (it would be about 1 under
  pure noise), 66% of cards exceed |z| = 2, and the card ranking correlates 0.79 between random halves of the drafts.
  For comparison, the same checks on win rate gave a spread of 1.6 and a split-half correlation of 0.38.
- **Most of that is colour and curve.** The card ranking mostly reflects what kind of deck the card goes into:
  Island and Romulus sit with long games, red and white aggressive cards with short ones. After removing deck colour mix,
  average mana value and land count from length (which explain 2.9% of variance in-sample), the z-score spread falls
  to 1.6, 22% of cards still exceed |z| = 2, and the half-to-half correlation falls to 0.32. So some card-level signal
  remains beyond colour and curve, but it is much smaller and is not proven to be a property of the cards themselves.

## Reading it for the project

Game length is the first thing in this dataset where deck choices show up clearly. That is probably because it is
a continuous quantity with far more information per game than a win or loss, and because aggro and control decks
really do play differently. It is not evidence that those differences translate into win rate; Stage 0, 0.5 and 1 say
they mostly do not, at this sample size.
