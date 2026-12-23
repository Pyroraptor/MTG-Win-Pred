# Stage 1 findings (checkpoint 1): opening hand and mulligans

**Result so far:** the mulligan count is a strong, clearly detectable predictor. The contents of the
hand add little beyond it on this much data, mostly the land count.

Data: TRK Traditional Draft, 20,795 games; draft-grouped, time-ordered split; test = the last week
(3,135 games). The hand is the seven cards drawn for the final hand (the columns always sum to 7); this is
an inference about the column definition, not yet confirmed with 17Lands. Full tables:
[results](results/stage1_trk/stage1.md).

## Win rate by lands in the seven cards seen (no mulligan, 16,830 games)

| lands | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| games | 201 | 4,464 | 6,468 | 4,338 | 1,258 | 98 |
| win rate | 55.2% | 64.0% | 68.4% | 64.3% | 57.1% | 44.9% |

The classic shape: three lands is best, and both flood and screw cost win rate. After one mulligan the
whole curve drops by roughly 10 points (about 50% to 54% at 2-4 lands).

## What each block adds (test log loss, difference with 95% draft-clustered interval; negative = better)

| comparison | logistic | LightGBM |
|---|---|---|
| mulligan count vs context only | -0.0119 [-0.0165, -0.0075] | -0.0116 [-0.0165, -0.0069] |
| hand contents vs mulligan count alone | -0.0034 [-0.0074, +0.0006] | +0.0006 [-0.0039, +0.0049] |
| hand + mulligans vs deck, on top of deck | -0.0133 [-0.0181, -0.0083] | -0.0150 [-0.0205, -0.0097] |
| (no-mulligan games only) hand on top of deck | -0.0036 [-0.0065, -0.0007] | -0.0013 [-0.0047, +0.0026] |

- Mulligan count is the one big, clear gain: about 0.012 log loss, more than twice the best deck-only
  gain in Stage 0 (0.0049) and well outside its interval.
- Hand contents beyond the mulligan count are not clearly detectable across both models. Logistic
  regression finds a small gain among no-mulligan games, LightGBM doesn't. Treat it as suggestive.
- With the skill proxy included the conclusions are unchanged (the proxy is leaky; compare differences only).

## Caveats

- Mulligans are a selection effect: players mulligan bad hands, so some of the mulligan effect is "this
  was a bad hand" rather than card disadvantage alone, and the rejected hands are not recorded.
- The kept hand (7 minus mulligans, after bottoming) cannot be identified, so the hand features describe the
  seven cards seen and understate how good a kept hand can be after a mulligan.
- Games with 3+ mulligans are too few (24 in this file) to say anything.

## Next

1. Simulator: shuffle real decks and compare simulated opening-hand land counts with the real
   zero-mulligan distribution before using it for anything.
2. Deck-level estimate: average the hand model over simulated hands, and check whether the result
   predicts deck win rate better than Stage 0.
