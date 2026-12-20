# Skill-controlled study

20,795 games, 3,346 drafts, 2026-11-10 to 2026-12-05. Splits are by draft and time (test = latest drafts).

**Read the numbers with the leak in mind.** The skill proxy may include the predicted game itself, so any model using it is optimistic, especially for low-volume players. The trustworthy comparisons are the *differences* below, and the high-volume population where the leak is small.

## Games by player-volume bucket
| user_n_games_bucket | games | drafts | win_rate | share_of_games |
|---|---|---|---|---|
| 1.000 | 36.000 | 12.000 | 0.111 | 0.002 |
| 5.000 | 784.000 | 126.000 | 0.559 | 0.038 |
| 10.000 | 3631.000 | 596.000 | 0.577 | 0.175 |
| 50.000 | 3301.000 | 531.000 | 0.621 | 0.159 |
| 100.000 | 11416.000 | 1822.000 | 0.630 | 0.549 |
| 500.000 | 1627.000 | 259.000 | 0.666 | 0.078 |

## Held-out test metrics (lower log loss is better)
| population | feature_set | model | n | log_loss | auc |
|---|---|---|---|---|---|
| all players | (none) | const | 3135 | 0.6628 | nan |
| all players | context | logreg | 3135 | 0.6618 | 0.5319 |
| all players | context | lightgbm | 3135 | 0.6587 | 0.5572 |
| all players | skill | logreg | 3135 | 0.6431 | 0.6012 |
| all players | skill | lightgbm | 3135 | 0.6458 | 0.5944 |
| all players | skill+context | logreg | 3135 | 0.6414 | 0.6071 |
| all players | skill+context | lightgbm | 3135 | 0.6436 | 0.6086 |
| all players | deck | logreg | 3135 | 0.6613 | 0.5326 |
| all players | deck | lightgbm | 3135 | 0.6600 | 0.5418 |
| all players | deck+context | logreg | 3135 | 0.6601 | 0.5408 |
| all players | deck+context | lightgbm | 3135 | 0.6579 | 0.5520 |
| all players | deck+skill+context | logreg | 3135 | 0.6480 | 0.5965 |
| all players | deck+skill+context | lightgbm | 3135 | 0.6436 | 0.6074 |
| players with >= 100 games | (none) | const | 1854 | 0.6607 | nan |
| players with >= 100 games | context | logreg | 1854 | 0.6589 | 0.5433 |
| players with >= 100 games | context | lightgbm | 1854 | 0.6584 | 0.5605 |
| players with >= 100 games | skill | logreg | 1854 | 0.6564 | 0.5507 |
| players with >= 100 games | skill | lightgbm | 1854 | 0.6564 | 0.5485 |
| players with >= 100 games | skill+context | logreg | 1854 | 0.6540 | 0.5686 |
| players with >= 100 games | skill+context | lightgbm | 1854 | 0.6557 | 0.5660 |
| players with >= 100 games | deck | logreg | 1854 | 0.6596 | 0.5254 |
| players with >= 100 games | deck | lightgbm | 1854 | 0.6584 | 0.5407 |
| players with >= 100 games | deck+context | logreg | 1854 | 0.6586 | 0.5445 |
| players with >= 100 games | deck+context | lightgbm | 1854 | 0.6573 | 0.5500 |
| players with >= 100 games | deck+skill+context | logreg | 1854 | 0.6530 | 0.5661 |
| players with >= 100 games | deck+skill+context | lightgbm | 1854 | 0.6549 | 0.5632 |

## What each block adds (log-loss difference a - b, 95% draft-clustered interval; negative = a better)
![What each block adds](study_deltas.png)

| population | model | a | b | delta_log_loss | ci_lo | ci_hi |
|---|---|---|---|---|---|---|
| all players | logreg | deck+skill+context | skill+context | 0.00655 | 0.00296 | 0.01066 |
| all players | logreg | deck+context | context | -0.00171 | -0.00418 | 0.00081 |
| all players | logreg | skill+context | context | -0.02035 | -0.02739 | -0.01419 |
| all players | lightgbm | deck+skill+context | skill+context | 0.00003 | -0.00274 | 0.00229 |
| all players | lightgbm | deck+context | context | -0.00083 | -0.00418 | 0.00280 |
| all players | lightgbm | skill+context | context | -0.01515 | -0.02140 | -0.00997 |
| players with >= 100 games | logreg | deck+skill+context | skill+context | -0.00101 | -0.00316 | 0.00154 |
| players with >= 100 games | logreg | deck+context | context | -0.00029 | -0.00151 | 0.00104 |
| players with >= 100 games | logreg | skill+context | context | -0.00488 | -0.00802 | -0.00217 |
| players with >= 100 games | lightgbm | deck+skill+context | skill+context | -0.00078 | -0.00211 | 0.00060 |
| players with >= 100 games | lightgbm | deck+context | context | -0.00103 | -0.00350 | 0.00157 |
| players with >= 100 games | lightgbm | skill+context | context | -0.00267 | -0.00601 | -0.00022 |

## Do per-card effects look like noise?
If no card matters, the z-score spread (`sd_z`) is near 1 and about 4.6% of cards exceed |z| = 2.
| population | adjustment | cards_tested | sd_z | mean_z_squared | share_abs_z_gt_2 | share_abs_z_gt_3 | expected_share_gt_2_if_noise | expected_share_gt_3_if_noise |
|---|---|---|---|---|---|---|---|---|
| all players | raw | 322 | 1.611 | 2.667 | 0.217 | 0.068 | 0.045 | 0.003 |
| all players | skill_adjusted | 322 | 1.262 | 1.605 | 0.121 | 0.012 | 0.045 | 0.003 |
| players with >= 100 games | raw | 308 | 1.326 | 1.789 | 0.127 | 0.032 | 0.045 | 0.003 |
| players with >= 100 games | skill_adjusted | 308 | 1.224 | 1.506 | 0.101 | 0.023 | 0.045 | 0.003 |

## Do card effects replicate across random halves of the drafts?
Rank correlation near 0 means the card ranking does not replicate (noise); clearly positive means real effects.
| population | adjustment | n_splits | mean_rank_corr | p10 | p90 |
|---|---|---|---|---|---|
| all players | raw | 40 | 0.377 | 0.322 | 0.433 |
| all players | skill_adjusted | 40 | 0.191 | 0.126 | 0.240 |
| players with >= 100 games | raw | 40 | 0.224 | 0.167 | 0.292 |
| players with >= 100 games | skill_adjusted | 40 | 0.144 | 0.088 | 0.212 |

Per-card tables: `card_effects_*_raw.csv` and `card_effects_*_skill_adjusted.csv` (effect = change in win probability when the card is in the deck; `testable` marks cards with enough games on both sides).
