# What goes with game length?

Associations only (descriptive, all games). Archetypes bundle features together, and the opposing deck is unseen.

## Nine deck features, simplified
Largest correlation between any two of these features: 0.40.
![simple](feature_effects_simple.png)

## All deck-level features, one at a time
![feature effects](feature_effects.png)

| feature | mean | sd | turns_per_sd | ci_lo | ci_hi | early_70pct | late_30pct |
|---|---|---|---|---|---|---|---|
| attr_n_color_R | 5.858 | 6.103 | -0.324 | -0.360 | -0.287 | -0.338 | -0.286 |
| attr_avg_mv | 3.111 | 0.359 | 0.318 | 0.277 | 0.356 | 0.322 | 0.313 |
| attr_mv6p | 1.632 | 1.392 | 0.297 | 0.254 | 0.334 | 0.292 | 0.307 |
| attr_n_color_U | 4.160 | 5.218 | 0.271 | 0.231 | 0.311 | 0.274 | 0.268 |
| attr_mv2 | 7.351 | 2.202 | -0.238 | -0.278 | -0.196 | -0.229 | -0.259 |
| attr_avg_toughness | 2.703 | 0.442 | 0.237 | 0.192 | 0.278 | 0.250 | 0.209 |
| attr_top_color_share | 0.558 | 0.107 | -0.215 | -0.253 | -0.176 | -0.219 | -0.206 |
| noncreature_spells | 6.026 | 2.239 | 0.186 | 0.143 | 0.230 | 0.170 | 0.228 |
| attr_n_creature | 14.326 | 2.332 | -0.175 | -0.219 | -0.132 | -0.181 | -0.163 |
| attr_n_color_W | 3.503 | 5.249 | -0.165 | -0.204 | -0.127 | -0.143 | -0.214 |
| attr_creature_share | 0.614 | 0.099 | -0.159 | -0.203 | -0.116 | -0.168 | -0.140 |
| attr_n_colors | 2.090 | 0.413 | 0.154 | 0.116 | 0.193 | 0.166 | 0.127 |
| attr_n_sorcery | 3.246 | 1.778 | 0.154 | 0.111 | 0.199 | 0.121 | 0.231 |
| attr_n_lands | 16.795 | 0.502 | 0.152 | 0.109 | 0.194 | 0.141 | 0.182 |
| attr_n_color_G | 5.909 | 5.922 | 0.152 | 0.108 | 0.194 | 0.144 | 0.166 |
| attr_avg_power | 2.726 | 0.390 | 0.112 | 0.069 | 0.157 | 0.122 | 0.092 |
| attr_mv4 | 3.266 | 1.554 | 0.109 | 0.066 | 0.150 | 0.118 | 0.091 |
| attr_n_nonland | 23.333 | 0.662 | -0.101 | -0.143 | -0.067 | -0.088 | -0.138 |
| attr_n_instant | 2.780 | 1.592 | 0.089 | 0.045 | 0.133 | 0.106 | 0.053 |
| attr_n_color_B | 4.933 | 5.049 | 0.089 | 0.047 | 0.131 | 0.091 | 0.086 |
| attr_mv_le1 | 2.216 | 1.483 | -0.069 | -0.112 | -0.027 | -0.073 | -0.062 |
| attr_mv5 | 2.651 | 1.359 | 0.065 | 0.021 | 0.111 | 0.064 | 0.070 |
| attr_mv3 | 6.217 | 1.852 | -0.060 | -0.106 | -0.019 | -0.068 | -0.045 |
| attr_n_legendary | 5.225 | 2.108 | -0.060 | -0.100 | -0.022 | -0.053 | -0.078 |
| attr_n_enchantment | 1.064 | 1.047 | 0.057 | 0.015 | 0.097 | 0.082 | -0.004 |
| attr_n_colorless | 0.856 | 0.984 | 0.047 | 0.006 | 0.090 | 0.040 | 0.058 |
| attr_n_uncommon | 7.387 | 2.358 | -0.036 | -0.073 | 0.006 | -0.025 | -0.059 |
| rare_plus | 2.165 | 1.399 | 0.027 | -0.014 | 0.064 | 0.019 | 0.046 |
| attr_n_rare | 1.777 | 1.270 | 0.025 | -0.020 | 0.062 | 0.017 | 0.046 |
| attr_n_artifact | 4.993 | 4.238 | -0.021 | -0.061 | 0.022 | 0.003 | -0.077 |
| attr_n_multicolor | 1.861 | 1.352 | 0.020 | -0.020 | 0.059 | 0.022 | 0.018 |
| attr_n_mythic | 0.387 | 0.620 | 0.010 | -0.031 | 0.051 | 0.010 | 0.008 |
| attr_n_common | 13.782 | 2.567 | -0.008 | -0.050 | 0.032 | -0.011 | -0.003 |

Replication, earlier 70% of drafts vs later 30%: Spearman 0.97, same sign for 94% of 33 features.

## Joint model of 11 interpretable features (turns per +1 SD, holding the others fixed)
| feature | turns_per_sd | ci_lo | ci_hi |
|---|---|---|---|
| attr_n_lands | 0.085 | 0.044 | 0.125 |
| attr_avg_mv | 0.283 | 0.228 | 0.337 |
| noncreature_spells | 0.216 | 0.165 | 0.260 |
| attr_n_enchantment | 0.072 | 0.028 | 0.111 |
| attr_n_artifact | 0.118 | 0.069 | 0.162 |
| attr_n_colors | 0.019 | -0.028 | 0.067 |
| attr_top_color_share | -0.103 | -0.149 | -0.051 |
| attr_avg_power | -0.070 | -0.122 | -0.016 |
| attr_avg_toughness | 0.059 | -0.003 | 0.118 |
| attr_n_multicolor | -0.021 | -0.057 | 0.016 |
| rare_plus | -0.053 | -0.098 | -0.011 |

## Per-card effects on length
Noise check (if no card mattered, sd_z is about 1): {'cards_tested': 301, 'sd_z': 4.425852574272843, 'mean_z_squared': 19.63288356633142, 'share_abs_z_gt_2': 0.6611295681063123, 'share_abs_z_gt_3': 0.4983388704318937, 'expected_share_gt_2_if_noise': 0.0455, 'expected_share_gt_3_if_noise': 0.0027}

Split-half replication of the card ranking: {'n_splits': 40, 'mean_rank_corr': 0.7863526935937981, 'p10': 0.7552997179795188, 'p90': 0.8103214275466707}

## Same, after removing deck colour mix, average mana value and land count from length
In-sample R2 of that adjustment: 0.029
Noise check: {'cards_tested': 301, 'sd_z': 1.5857799446120942, 'mean_z_squared': 2.524932441135469, 'share_abs_z_gt_2': 0.21926910299003322, 'share_abs_z_gt_3': 0.053156146179401995, 'expected_share_gt_2_if_noise': 0.0455, 'expected_share_gt_3_if_noise': 0.0027}
Split-half replication: {'n_splits': 40, 'mean_rank_corr': 0.31809587946148205, 'p10': 0.2708260846917765, 'p90': 0.37304851578764076}

![card extremes](card_effects_extremes.png)

| card | games_with_card | mean_turns_with_card | turns_effect | se | z |
|---|---|---|---|---|---|
| Red Alert! | 175 | 7.829 | -0.920 | 0.154 | -5.958 |
| Sarcophagus, Ship of the Dead | 1819 | 8.010 | -0.801 | 0.061 | -13.231 |
| Starfleet Security | 1800 | 8.047 | -0.759 | 0.066 | -11.519 |
| Test of Identity | 754 | 8.057 | -0.709 | 0.114 | -6.241 |
| Targ Wrangler | 1360 | 8.081 | -0.706 | 0.081 | -8.748 |
| Captain's Tutelage | 1836 | 8.104 | -0.698 | 0.065 | -10.778 |
| Worf, Honor-Bound Warrior | 1085 | 8.124 | -0.651 | 0.076 | -8.568 |
| Cantankerous Captain | 4827 | 8.249 | -0.640 | 0.049 | -13.116 |
| La'An Noonien-Singh, Security | 2151 | 8.170 | -0.636 | 0.065 | -9.754 |
| General Chang, Cold Warrior | 579 | 8.128 | -0.630 | 0.128 | -4.927 |

| card | games_with_card | mean_turns_with_card | turns_effect | se | z |
|---|---|---|---|---|---|
| Live Long and Prosper | 115 | 9.443 | 0.707 | 0.200 | 3.543 |
| The Destruction of Praxis | 800 | 9.412 | 0.699 | 0.129 | 5.415 |
| Rules of Acquisition | 108 | 9.435 | 0.698 | 0.279 | 2.505 |
| Hallowed Fountain | 577 | 9.406 | 0.684 | 0.150 | 4.574 |
| Cloak and Phaser | 2912 | 9.302 | 0.653 | 0.064 | 10.262 |
| Romulus | 3095 | 9.288 | 0.644 | 0.059 | 10.974 |
| Ensign Pavel Chekov | 1777 | 9.318 | 0.632 | 0.080 | 7.917 |
| Island | 9864 | 9.067 | 0.622 | 0.042 | 14.776 |
| Deep Space Scan | 373 | 9.343 | 0.614 | 0.147 | 4.168 |
| The Caretaker | 651 | 9.315 | 0.593 | 0.114 | 5.217 |
