# Stage 0.5: deck-level card attributes

20,795 games; 32 attribute features from 341/341 matched cards.

## Test metrics
| population | feature_set | model | n | log_loss | auc |
|---|---|---|---|---|---|
| all players | context | logreg | 3135 | 0.6618 | 0.5319 |
| all players | context | lightgbm | 3135 | 0.6587 | 0.5572 |
| all players | attr+context | logreg | 3135 | 0.6620 | 0.5276 |
| all players | attr+context | lightgbm | 3135 | 0.6596 | 0.5435 |
| all players | deck+context | logreg | 3135 | 0.6601 | 0.5408 |
| all players | deck+context | lightgbm | 3135 | 0.6579 | 0.5520 |
| all players | attr+deck+context | logreg | 3135 | 0.6599 | 0.5434 |
| all players | attr+deck+context | lightgbm | 3135 | 0.6579 | 0.5556 |
| all players | skill+context | logreg | 3135 | 0.6414 | 0.6071 |
| all players | skill+context | lightgbm | 3135 | 0.6436 | 0.6086 |
| all players | attr+skill+context | logreg | 3135 | 0.6416 | 0.6058 |
| all players | attr+skill+context | lightgbm | 3135 | 0.6454 | 0.6003 |
| all players | deck+skill+context | logreg | 3135 | 0.6480 | 0.5965 |
| all players | deck+skill+context | lightgbm | 3135 | 0.6436 | 0.6074 |
| players with >= 100 games | context | logreg | 1854 | 0.6589 | 0.5433 |
| players with >= 100 games | context | lightgbm | 1854 | 0.6584 | 0.5605 |
| players with >= 100 games | attr+context | logreg | 1854 | 0.6615 | 0.5219 |
| players with >= 100 games | attr+context | lightgbm | 1854 | 0.6608 | 0.5225 |
| players with >= 100 games | deck+context | logreg | 1854 | 0.6586 | 0.5445 |
| players with >= 100 games | deck+context | lightgbm | 1854 | 0.6573 | 0.5500 |
| players with >= 100 games | attr+deck+context | logreg | 1854 | 0.6578 | 0.5458 |
| players with >= 100 games | attr+deck+context | lightgbm | 1854 | 0.6590 | 0.5400 |
| players with >= 100 games | skill+context | logreg | 1854 | 0.6540 | 0.5686 |
| players with >= 100 games | skill+context | lightgbm | 1854 | 0.6557 | 0.5660 |
| players with >= 100 games | attr+skill+context | logreg | 1854 | 0.6546 | 0.5552 |
| players with >= 100 games | attr+skill+context | lightgbm | 1854 | 0.6567 | 0.5519 |
| players with >= 100 games | deck+skill+context | logreg | 1854 | 0.6530 | 0.5661 |
| players with >= 100 games | deck+skill+context | lightgbm | 1854 | 0.6549 | 0.5632 |

## Differences (a - b log loss, 95% draft-clustered interval; negative = a better)
| population | model | a | b | delta_log_loss | ci_lo | ci_hi |
|---|---|---|---|---|---|---|
| all players | logreg | attr+context | context | 0.00029 | -0.00195 | 0.00286 |
| all players | logreg | attr+deck+context | deck+context | -0.00012 | -0.00068 | 0.00042 |
| all players | logreg | attr+skill+context | skill+context | 0.00015 | -0.00157 | 0.00206 |
| all players | logreg | attr+context | deck+context | 0.00199 | -0.00058 | 0.00460 |
| all players | lightgbm | attr+context | context | 0.00085 | -0.00192 | 0.00388 |
| all players | lightgbm | attr+deck+context | deck+context | -0.00003 | -0.00230 | 0.00220 |
| all players | lightgbm | attr+skill+context | skill+context | 0.00185 | -0.00082 | 0.00416 |
| all players | lightgbm | attr+context | deck+context | 0.00168 | -0.00168 | 0.00504 |
| players with >= 100 games | logreg | attr+context | context | 0.00257 | -0.00036 | 0.00631 |
| players with >= 100 games | logreg | attr+deck+context | deck+context | -0.00079 | -0.00241 | 0.00111 |
| players with >= 100 games | logreg | attr+skill+context | skill+context | 0.00056 | -0.00151 | 0.00282 |
| players with >= 100 games | logreg | attr+context | deck+context | 0.00286 | 0.00025 | 0.00593 |
| players with >= 100 games | lightgbm | attr+context | context | 0.00243 | -0.00068 | 0.00568 |
| players with >= 100 games | lightgbm | attr+deck+context | deck+context | 0.00169 | -0.00099 | 0.00453 |
| players with >= 100 games | lightgbm | attr+skill+context | skill+context | 0.00104 | -0.00142 | 0.00345 |
| players with >= 100 games | lightgbm | attr+context | deck+context | 0.00346 | 0.00058 | 0.00663 |
