# Stage 0 results (deck composition -> win probability)

Games: 20,795 across 3,346 drafts, 341 cards. Split by draft and time: train 14,560 / val 3,100 / test 3,135 games (test drafts are the latest).

## Held-out test metrics
| model | n | base_rate | mean_pred | log_loss | brier | auc | ece |
|---|---|---|---|---|---|---|---|
| const | 3135 | 0.6226 | 0.6179 | 0.6628 | 0.2350 | nan | 0.0251 |
| colors_shrunk | 3135 | 0.6226 | 0.6195 | 0.6629 | 0.2350 | 0.5060 | 0.0283 |
| logreg | 3135 | 0.6226 | 0.6226 | 0.6601 | 0.2337 | 0.5408 | 0.0288 |
| lightgbm | 3135 | 0.6226 | 0.6245 | 0.6579 | 0.2327 | 0.5520 | 0.0191 |

## Log-loss difference with 95% draft-clustered bootstrap interval (negative = first model better)
| a | b | delta_log_loss | ci_lo | ci_hi |
|---|---|---|---|---|
| colors_shrunk | const | 0.00006 | -0.00150 | 0.00168 |
| logreg | const | -0.00275 | -0.00554 | 0.00014 |
| lightgbm | const | -0.00492 | -0.00844 | -0.00148 |
| lightgbm | logreg | -0.00217 | -0.00409 | -0.00027 |

## Deck-level check (decks with at least 8 test games)
| model | n_decks | min_games | weighted_corr | weighted_mae |
|---|---|---|---|---|
| const | 32 | 8 | nan | 0.1057 |
| colors_shrunk | 32 | 8 | -0.1898 | 0.1147 |
| logreg | 32 | 8 | 0.2466 | 0.1106 |
| lightgbm | 32 | 8 | 0.2169 | 0.1129 |

Figures: `calibration.png`, `weekly_log_loss.png`. Per-card sanity checks: `logreg_coefficients.csv`, `lightgbm_importance.csv`.

## Walk-forward folds (mean over folds)
| model | n | base_rate | mean_pred | log_loss | brier | auc | ece |
|---|---|---|---|---|---|---|---|
| colors_shrunk | 2574 | 0.6162 | 0.6217 | 0.6654 | 0.2363 | 0.5166 | 0.0247 |
| const | 2574 | 0.6162 | 0.6191 | 0.6659 | 0.2365 | nan | 0.0252 |
| lightgbm | 2574 | 0.6162 | 0.6231 | 0.6633 | 0.2353 | 0.5429 | 0.0269 |
| logreg | 2574 | 0.6162 | 0.6224 | 0.6641 | 0.2356 | 0.5375 | 0.0261 |
