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

---

# Stage 1, part 2: simulating opening hands from a decklist

**Result:** the simulator works and its mulligan behaviour holds up on held-out drafts. The deck-level
win probability it produces does not beat context alone, because decks barely differ in the one thing
the hand model can really use (land count).

## The simulator

Each stage draws seven random cards from the deck (a new seven after every mulligan). The player keeps
with a probability that depends on the number of lands. Rejected hands are never recorded, but because every
stage is a uniformly random seven, the keep probability can still be recovered. For each land count it is
(kept hands) / (hands we expect to have been drawn, from the hypergeometric distribution for that game's deck).
A test with a known policy recovers it to within 3 points on the well-populated land counts.

Keep rates estimated on training games (first look / after one mulligan):

| lands in the seven | <=1 | 2 | 3 | 4 | 5 | >=6 |
|---|---|---|---|---|---|---|
| first hand | 9% | 84% | 96% | 97% | 76% | 33% |
| after a mulligan | 31% | 95% | 97% | 98% | 94% | 68% |

Check on the held-out last week (policy fit on earlier drafts only):

| | predicted | observed |
|---|---|---|
| no mulligan | 80.9% | 80.6% |
| one mulligan | 16.9% | 17.1% |
| two or more | 2.2% | 2.3% |

The land-count mix of the final seven agrees within about one point per bin (three lands 37.6% vs 38.6%).
The mulligan-rate check by predicted risk covers a narrow range (18% to 24%), since decks differ little, so it
says the policy is not obviously wrong, not that it ranks decks well.

## Deck-level estimate

P(win | deck, play/draw, game) = sum over mulligan counts of P(mulligans | deck) times the expected hand-model
win probability for hands kept at that stage. Hands are sampled per deck, stratified by land count so the
dominant source of variation is exact. 2,211 distinct decks in the validation and test weeks.

| test log loss | |
|---|---|
| simulated deck, full hand model | 0.6620 |
| simulated deck, lands-only hand model | 0.6615 |
| context only (logistic / LightGBM) | 0.6618 / 0.6587 |
| deck composition + context (logistic / LightGBM) | 0.6601 / 0.6579 |

- Against context-only logistic regression (same context inputs): +0.0002 [-0.0015, +0.0020] for the full
  model and -0.0002 [-0.0006, +0.0002] for the lands-only one. No gain.
- Against LightGBM on context: +0.0033 [+0.0003, +0.0060] (full) and +0.0028 [+0.0008, +0.0049]
  (lands-only), i.e. worse. That gap is most likely from LightGBM using interactions among play/draw and
  game number that the logistic hand model lacks, not from anything about decks.
- **The full hand model's deck-to-deck spread is noise.** Its predicted win probabilities vary by 2.3 points
  (standard deviation, within a context), but that comes from noisy coefficients on the non-land hand
  features. Restricting the hand model to land features cuts the spread to 0.1 points, and the test score
  barely changes.
- **Land count barely moves the estimate.** Under the lands-only model the predicted effect is about +0.2
  points for 15 and 16 land decks, -0.04 for 17 and -0.4 for 18 (the 18-land group has only 31 test games). The
  win rate in the data is nearly flat between two and four lands in the opening hand, and almost all decks
  run 16 or 17, so shifting the average by 0.2 lands changes little.

## What this says about the original goal

The deck-to-win-rate pipeline works end to end, and the mulligan and land mechanics are real and measurable.
But for the decks in this data, those mechanics separate decks by about a tenth of a point, far below what 3,000
test games can detect. A deck's win rate in this dataset is mostly who is playing, play versus draw, and
whatever the cards themselves do, and the cards' individual effects were too noisy to estimate in Stage 0.

## Options from here

1. **Stage 2 (game length).** Model how long games last, using the decomposition in the roadmap, since fast
   and slow decks may differ more than land counts do. The `num_turns` column is a round counter.
2. **More data.** More sets or queues, with card-agnostic features, to see whether any deck-level effect
   shows up. We estimated about 5 to 7 times the data for reliable per-card rankings; hand and curve features
   may need less, but we haven't measured that.
3. **Stop at Stage 1 and write up.** The negative results are well-supported and a complete story.
