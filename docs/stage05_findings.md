# Stage 0.5 findings: deck-level card attributes

**Result: no.** Replacing 341 sparse card indicators with 32 dense deck features (land count, mana-curve
bins, average mana value, counts by type, color and rarity, number of colors, average power and
toughness) does not predict wins better than context alone, with or without a skill proxy.

Data: Star Trek (TRK) Traditional Draft, 20,795 games, 3,346 drafts; train/val/test split by draft and time
(test = the last week, 3,135 games). All 341 cards matched Scryfall attributes (one needed a name fix:
17Lands writes `All Good Things . . .`, Scryfall `All Good Things...`).

## What was compared

Test log loss (lower is better), LightGBM, all players. Full tables: [results](results/stage05_trk/stage05.md).

| features | log loss |
|---|---|
| context only | 0.6587 |
| + deck attributes | 0.6596 |
| card indicators + context (Stage 0) | 0.6579 |
| attributes + card indicators + context | 0.6579 |
| skill proxy + context | 0.6436 |
| attributes + skill proxy + context | 0.6454 |

Draft-clustered 95% intervals for "what do attributes add" all include zero:

- attributes vs context only: +0.0009 [-0.0019, +0.0039] (LightGBM), +0.0003 [-0.0020, +0.0029] (logistic)
- attributes on top of card indicators: -0.00003 [-0.0023, +0.0022] (LightGBM)
- attributes on top of the skill proxy: +0.0019 [-0.0008, +0.0042] (LightGBM)

Among players with 100+ games, attributes alone were nominally *worse* than card indicators (+0.0035
[+0.0006, +0.0066], LightGBM), the only interval excluding zero, and it points the wrong way.

## Reading it

- Positive deltas mean the extra features hurt. With this much noise, extra columns mostly add variance.
- The Stage 0 conclusion stands: the bottleneck is sample size, and the deck explains little of the
  outcome next to who is playing and who is on the play.
- Within one set, decks are fairly similar on these coarse dimensions ,
  so there is little variation for the aggregates to use (land count averages 16.8 with a standard deviation of 0.5; average mana value 3.1 with 0.36). A mix of sets could show more, but that
  needs a different design, since power level is set-specific.
- This does not show curve and color don't matter in Magic. It shows that this dataset, at this size,
  cannot detect their effect through whole-deck aggregates.

## Method notes

- Attribute columns pass an allow-list (`ATTRIBUTE_COLUMNS`) before aggregation; non-static fields
  (prices, play statistics, win rates) are refused. Cards that fail to match fill more than 1% of
  deck slots cause an error.
- Attributes were fetched from Scryfall (`python -m mtgwin.card_data`) and are not committed. See
  Scryfall's terms on republishing data.

## What this means for the roadmap

Skip further feature engineering on deck composition. The next informative step is Stage 1 (opening
hand and mulligans), where the data has a large, real effect (win rate 65% with no mulligan, 50% with
one, 33% with two) rather than a subtle one.
