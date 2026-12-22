# Data dictionary (fill in as you verify)

Source: 17Lands public datasets, CC BY 4.0 (see the README for attribution).

Every row below is an assumption the code makes about the 17Lands game-data file.
Check each against your file, mark it verified, and note how. This file is worth
keeping in the repo: it shows the project rests on checked facts, not guesses.

Column names live in `mtgwin/config.py` (`ColumnMap`). If your file differs, change them there.

| Column(s) | Assumed meaning | Used in Stage 0? | Verified? | How verified / notes |
|---|---|---|---|---|
| `draft_id` | One draft run; games from the same draft share a deck and player | Split key, grouping | | |
| `draft_time` | When the draft started | Time ordering of splits | | |
| `game_number` | 1, 2, or 3 within a match (best-of-three) | Context feature | | |
| `on_play` | Whether the player was on the play | Context feature | | Check the game-1 rate: near 50% suggests random; in games 2/3 the previous loser usually chooses |
| `won` | Game outcome (label) | Label only | | |
| `rank` | Player's rank when the game was played | Context feature | | |
| `build_index` | Which deck build within a draft (if several) | Deck grouping in evaluation | | |
| `main_colors` | Deck's main colors | Color-pair baseline | | |
| `expansion`, `event_type` | Set code and queue type | Filtering in `prepare` | | |
| `deck_<card>` | Copies of the card in the deck as played this game | **Features** | | |
| `opening_hand_<card>` | The seven cards drawn for the final hand; they always sum to 7, even after mulligans, so they appear to include any cards later bottomed (London mulligan). The kept hand (7 minus mulligans) cannot be identified | **Excluded** (Stage 1) | yes | `scripts/check_turn_counts.py`: hand size is 7 in all 20,795 games. Worth confirming the definition with 17Lands |
| `drawn_<card>` | Cards drawn after the opening hand (excludes it), including cards drawn by card effects | **Excluded** (Stage 1+) | yes | Excludes the opening hand (checked by hand). Includes extra draws: 48% of on-the-play games drew more than `num_turns - 1` cards |
| `tutored_<card>` | Cards fetched by effects | **Excluded** | | |
| `sideboard_<card>` | Sideboard contents | **Excluded** for now | | |
| `num_mulligans` | Mulligans taken | **Excluded** (Stage 1) | | |
| `num_turns` | A round counter: one full turn cycle for both players. It is the round in which the game ended, even if the player on the draw did not take that many turns | **Excluded** (outcome-dependent) | yes | Confirmed by a 17Lands community reply, and consistent with the data via `scripts/check_turn_counts.py`: cards drawn never fall below `num_turns - 1` (15 exceptions in 9,752 on-the-play games, 1 in 11,043 on-the-draw games) |
| `opp_rank`, `opp_colors`, `opp_num_mulligans` | Opponent information | **Excluded** | | |
| `user_game_win_rate_bucket` (if present) | Player's overall win-rate bucket | **Not used** | | Likely computed over all of that player's games, including this one and later ones, which would leak the outcome |

## Open questions to settle

- What do the `tutored_*` columns cover? 31.6% of games have at least one tutored card.
- Do the opening-hand columns include bottomed cards, as the always-7 pattern suggests?
- How do early concessions behave? Very short games are rare in this file (2.0% end by round 4; 0.13% at round 2), so they are not obviously dominating.
- Which game types appear (best-of-one vs best-of-three)? This project restricts to best-of-three.
- How many games per deck, and how many distinct players, are there in a set? (There is no player id, so the same player can appear in train and test; time splits reduce this but cannot remove it.)

## Verified on the TRK TradDraft file (2026-12-20)

- 20,795 games, 3,346 drafts, draft dates 2026-11-10 to 2026-12-05 (about 3.5 weeks). `expansion` = TRK and `event_type` = TradDraft throughout.
- `rank` and `opp_rank` are entirely empty in this file; `prepare` drops them. There are no opponent skill columns.
- `user_n_games_bucket` takes values 1, 5, 10, 50, 100, 500. `user_game_win_rate_bucket` runs from 0.00 to 0.92 in steps of 0.02 (some steps absent); 30 games have it missing.
- **Leak evidence for the skill buckets:** the 26 games at win-rate bucket 0.00 among 1-game players all lost, and all 30 games with a missing win-rate bucket were wins. The buckets evidently include the game being predicted, at least for low-volume players. Games by volume bucket: 1: 0.2%, 5: 3.8%, 10: 17.5%, 50: 15.9%, 100: 54.9%, 500: 7.8%.
- `num_mulligans` has a large effect on win rate (0: 0.650, 1: 0.505, 2: 0.326), so Stage 1 (opening hand) should carry far more signal than deck contents alone.
- `on_play`: 63.3% win rate on the play vs 60.6% on the draw. `game_number`: game 3 is lower (59.0%) than games 1 and 2 (62.2%, 62.7%).
- `build_index` goes up to 11, but 99% of games are builds 0 to 3.

## Added 2026-12-22: turn counts and opening hands

- `num_turns` is a round counter (see the table above). On the play, the player has taken exactly
  `num_turns` turns and, with no draw on turn 1, has drawn at least `num_turns - 1` cards. On the draw, the
  player has taken `num_turns` turns if the game ended on their own turn, or `num_turns - 1` if it ended on the
  opponent's. In this file, on-the-play games have exactly `num_turns - 1` draws 51.9% of the time and more
  than that 48.0% of the time (extra-draw effects). On the draw, the figures are `num_turns - 1` draws
  24.6%, `num_turns` draws 36.3%, and more than `num_turns` 39.0%.
- Reproduce with `python scripts/check_turn_counts.py <game_data.csv.gz>`.
