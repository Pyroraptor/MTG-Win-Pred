# Stage 1, part 2: simulated opening hands

## Keep policy estimated on training games
| stage | lands | kept | expected_drawn | keep_rate | raw_ratio |
|---|---|---|---|---|---|
| 0 | <=1 | 148 | 1643.109 | 0.090 | 0.090 |
| 0 | 2 | 3106 | 3677.966 | 0.844 | 0.844 |
| 0 | 3 | 4498 | 4684.223 | 0.960 | 0.960 |
| 0 | 4 | 3078 | 3184.338 | 0.967 | 0.967 |
| 0 | 5 | 873 | 1152.072 | 0.758 | 0.758 |
| 0 | >=6 | 71 | 218.292 | 0.325 | 0.325 |
| 1 | <=1 | 99 | 317.816 | 0.312 | 0.312 |
| 1 | 2 | 673 | 706.942 | 0.952 | 0.952 |
| 1 | 3 | 867 | 895.772 | 0.968 | 0.968 |
| 1 | 4 | 594 | 606.039 | 0.980 | 0.980 |
| 1 | 5 | 204 | 218.266 | 0.935 | 0.935 |
| 1 | >=6 | 28 | 41.165 | 0.680 | 0.680 |

## Policy check on held-out later drafts (fit on training games only)
| quantity | predicted | observed |
|---|---|---|
| P(mulligans = 0) | 0.8088 | 0.8064 |
| P(mulligans = 1) | 0.1692 | 0.1710 |
| P(mulligans = 2+) | 0.0219 | 0.0226 |
| final seven has <=1 lands | 0.0194 | 0.0153 |
| final seven has 2 lands | 0.2648 | 0.2651 |
| final seven has 3 lands | 0.3756 | 0.3863 |
| final seven has 4 lands | 0.2572 | 0.2533 |
| final seven has 5 lands | 0.0758 | 0.0756 |
| final seven has >=6 lands | 0.0071 | 0.0045 |

Mulligan rate by predicted quintile (held-out):
| q | games | predicted | observed |
|---|---|---|---|
| (0.169, 0.186] | 2305 | 0.1854 | 0.1896 |
| (0.186, 0.207] | 726 | 0.2044 | 0.1997 |
| (0.207, 0.239] | 104 | 0.2258 | 0.2404 |

## Deck-level win probability: held-out test metrics
| model | n | log_loss | auc |
|---|---|---|---|
| simulated deck (uncalibrated) | 3135 | 0.6620 | 0.5267 |
| simulated deck (recalibrated on val) | 3135 | 0.6622 | 0.5267 |
| context / logreg | 3135 | 0.6618 | 0.5319 |
| context / lightgbm | 3135 | 0.6587 | 0.5572 |
| deck+context / logreg | 3135 | 0.6601 | 0.5408 |
| deck+context / lightgbm | 3135 | 0.6579 | 0.5520 |

## Differences (a - b log loss, 95% draft-clustered interval; negative = a better)
| a | b | delta_log_loss | ci_lo | ci_hi |
|---|---|---|---|---|
| simulated deck (uncalibrated) | context / logreg | 0.00021 | -0.00153 | 0.00199 |
| simulated deck (uncalibrated) | context / lightgbm | 0.00326 | 0.00028 | 0.00601 |
| simulated deck (uncalibrated) | deck+context / logreg | 0.00191 | -0.00053 | 0.00441 |
| simulated deck (uncalibrated) | deck+context / lightgbm | 0.00408 | 0.00079 | 0.00717 |
| simulated deck (recalibrated on val) | context / logreg | 0.00047 | -0.00161 | 0.00257 |
| simulated deck (recalibrated on val) | context / lightgbm | 0.00352 | 0.00038 | 0.00637 |
| simulated deck (recalibrated on val) | deck+context / logreg | 0.00218 | -0.00034 | 0.00490 |
| simulated deck (recalibrated on val) | deck+context / lightgbm | 0.00435 | 0.00109 | 0.00775 |

## How much do decks differ in the simulation?
{
  "sd_within_context": 0.022864563700600395,
  "min": -0.06606925436441502,
  "max": 0.06221033261465314,
  "slope_on_logit": 1.1800748570293742,
  "n_unique_decks": 2211,
  "hands_per_deck": 96
}

Predicted win probability relative to the context average, by deck land count:
| deck_lands | games | mean_rel_p |
|---|---|---|
| 15 | 45 | 0.0000 |
| 16 | 626 | 0.0009 |
| 17 | 2424 | -0.0000 |
| 18 | 31 | -0.0116 |
