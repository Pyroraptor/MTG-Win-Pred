# Stage 1: opening hand and mulligans

## Win rate by lands in the seven cards seen, per mulligan count
| mulligans | lands_in_seven | games | win_rate |
|---|---|---|---|
| 0 | 0 | 1 | 0.000 |
| 0 | 1 | 201 | 0.552 |
| 0 | 2 | 4464 | 0.640 |
| 0 | 3 | 6468 | 0.684 |
| 0 | 4 | 4338 | 0.643 |
| 0 | 5 | 1258 | 0.571 |
| 0 | 6 | 98 | 0.449 |
| 0 | 7 | 2 | 0.500 |
| 1 | 1 | 133 | 0.323 |
| 1 | 2 | 987 | 0.499 |
| 1 | 3 | 1237 | 0.524 |
| 1 | 4 | 836 | 0.536 |
| 1 | 5 | 280 | 0.464 |
| 1 | 6 | 37 | 0.324 |
| 1 | 7 | 2 | 0.000 |
| 2 | 1 | 31 | 0.290 |
| 2 | 2 | 118 | 0.297 |
| 2 | 3 | 165 | 0.309 |
| 2 | 4 | 91 | 0.407 |
| 2 | 5 | 19 | 0.368 |
| 2 | 6 | 5 | 0.200 |
| 3 | 2 | 6 | 0.500 |
| 3 | 3 | 8 | 0.000 |
| 3 | 4 | 4 | 1.000 |
| 3 | 5 | 5 | 0.200 |
| 4 | 4 | 1 | 0.000 |

## Test metrics
| population | feature_set | model | n | log_loss | auc |
|---|---|---|---|---|---|
| all games | context | logreg | 3135 | 0.6618 | 0.5319 |
| all games | context | lightgbm | 3135 | 0.6587 | 0.5572 |
| all games | mull+context | logreg | 3135 | 0.6499 | 0.5938 |
| all games | mull+context | lightgbm | 3135 | 0.6472 | 0.6049 |
| all games | hand+context | logreg | 3135 | 0.6465 | 0.6047 |
| all games | hand+context | lightgbm | 3135 | 0.6478 | 0.5988 |
| all games | deck+context | logreg | 3135 | 0.6601 | 0.5408 |
| all games | deck+context | lightgbm | 3135 | 0.6579 | 0.5520 |
| all games | deck+hand+context | logreg | 3135 | 0.6467 | 0.6018 |
| all games | deck+hand+context | lightgbm | 3135 | 0.6429 | 0.6160 |
| all games | skill+context | logreg | 3135 | 0.6414 | 0.6071 |
| all games | skill+context | lightgbm | 3135 | 0.6437 | 0.6077 |
| all games | skill+hand+context | logreg | 3135 | 0.6279 | 0.6455 |
| all games | skill+hand+context | lightgbm | 3135 | 0.6322 | 0.6400 |
| all games | skill+deck+context | logreg | 3135 | 0.6480 | 0.5965 |
| all games | skill+deck+context | lightgbm | 3135 | 0.6441 | 0.6041 |
| all games | skill+deck+hand+context | logreg | 3135 | 0.6339 | 0.6361 |
| all games | skill+deck+hand+context | lightgbm | 3135 | 0.6322 | 0.6417 |
| no mulligan | context | logreg | 2528 | 0.6398 | 0.5468 |
| no mulligan | context | lightgbm | 2528 | 0.6365 | 0.5677 |
| no mulligan | hand+context | logreg | 2528 | 0.6346 | 0.5688 |
| no mulligan | hand+context | lightgbm | 2528 | 0.6365 | 0.5593 |
| no mulligan | deck+context | logreg | 2528 | 0.6376 | 0.5529 |
| no mulligan | deck+context | lightgbm | 2528 | 0.6343 | 0.5689 |
| no mulligan | deck+hand+context | logreg | 2528 | 0.6340 | 0.5713 |
| no mulligan | deck+hand+context | lightgbm | 2528 | 0.6330 | 0.5751 |
| no mulligan | skill+context | logreg | 2528 | 0.6209 | 0.6089 |
| no mulligan | skill+context | lightgbm | 2528 | 0.6230 | 0.6100 |
| no mulligan | skill+hand+context | logreg | 2528 | 0.6169 | 0.6194 |
| no mulligan | skill+hand+context | lightgbm | 2528 | 0.6224 | 0.6107 |
| no mulligan | skill+deck+context | logreg | 2528 | 0.6267 | 0.5997 |
| no mulligan | skill+deck+context | lightgbm | 2528 | 0.6241 | 0.6055 |
| no mulligan | skill+deck+hand+context | logreg | 2528 | 0.6235 | 0.6095 |
| no mulligan | skill+deck+hand+context | lightgbm | 2528 | 0.6206 | 0.6144 |

## Differences (a - b log loss, 95% draft-clustered interval; negative = a better)
| population | model | a | b | delta_log_loss | ci_lo | ci_hi |
|---|---|---|---|---|---|---|
| all games | logreg | mull+context | context | -0.01189 | -0.01650 | -0.00749 |
| all games | logreg | hand+context | mull+context | -0.00337 | -0.00739 | 0.00060 |
| all games | logreg | deck+hand+context | deck+context | -0.01333 | -0.01810 | -0.00832 |
| all games | logreg | hand+context | deck+context | -0.01356 | -0.01894 | -0.00690 |
| all games | logreg | skill+hand+context | skill+context | -0.01347 | -0.01834 | -0.00888 |
| all games | lightgbm | mull+context | context | -0.01156 | -0.01647 | -0.00687 |
| all games | lightgbm | hand+context | mull+context | 0.00063 | -0.00394 | 0.00490 |
| all games | lightgbm | deck+hand+context | deck+context | -0.01500 | -0.02050 | -0.00966 |
| all games | lightgbm | hand+context | deck+context | -0.01011 | -0.01600 | -0.00318 |
| all games | lightgbm | skill+hand+context | skill+context | -0.01143 | -0.01679 | -0.00663 |
| no mulligan | logreg | deck+hand+context | deck+context | -0.00362 | -0.00651 | -0.00066 |
| no mulligan | logreg | hand+context | deck+context | -0.00303 | -0.00815 | 0.00161 |
| no mulligan | logreg | skill+hand+context | skill+context | -0.00401 | -0.00808 | 0.00051 |
| no mulligan | lightgbm | deck+hand+context | deck+context | -0.00131 | -0.00473 | 0.00264 |
| no mulligan | lightgbm | hand+context | deck+context | 0.00215 | -0.00270 | 0.00758 |
| no mulligan | lightgbm | skill+hand+context | skill+context | -0.00058 | -0.00399 | 0.00331 |
