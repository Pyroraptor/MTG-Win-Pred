"""Synthetic data shaped like the 17Lands game files, with a known planted signal.

Used for tests and for smoke-testing the pipeline before touching real data. It
includes the leaky per-game columns (opening hand, drawn cards, turns) on
purpose, so the tests can confirm Stage 0 ignores them.

Planted truth: each spell has a strength, one pair of cards has a synergy bonus,
land count has a sweet spot at 17, drafters have a latent skill that is shared by
all games in a draft, and a handful of card strengths change halfway through
(metagame drift).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COLORS = "WUBRG"
BASICS = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}
RANKS = ["bronze", "silver", "gold", "platinum", "diamond", "mythic"]
PREFIXES = ("opening_hand_", "drawn_", "tutored_", "deck_", "sideboard_")


def card_names() -> tuple[list[str], list[str]]:
    lands = [BASICS[c] for c in COLORS]
    spells = []
    for c in COLORS:
        spells.append(f"{c}'s Edict, Greater")  # apostrophe + comma: exercises SQL quoting
        spells += [f"{c} Spell {i}" for i in range(1, 14)]
    return lands, spells


def make_synthetic(n_drafts: int = 600, seed: int = 0, n_weeks: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rng_skill = np.random.default_rng(seed + 12345)  # separate stream: skill columns don't disturb the rest
    lands, spells = card_names()
    all_cards = lands + spells
    n_land, n_spell = len(lands), len(spells)
    spell_color = np.repeat(np.arange(5), 14)

    strength = rng.normal(0, 0.20, n_spell)
    late = strength.copy()
    drift_idx = rng.choice(n_spell, 8, replace=False)
    late[drift_idx] += rng.normal(0, 0.35, 8)
    syn_a, syn_b = 0, 1  # two cards of the same color

    t0 = pd.Timestamp("2024-09-01")
    recs, deck_rows, hand_rows, drawn_rows = [], [], [], []
    for d in range(n_drafts):
        cpair = rng.choice(5, 2, replace=False)
        rank_i = int(rng.choice(6, p=[0.05, 0.15, 0.25, 0.25, 0.2, 0.1]))
        skill = 0.12 * rank_i + rng.normal(0, 0.25)
        start = t0 + pd.Timedelta(hours=float(rng.uniform(0, n_weeks * 7 * 24)))
        is_late = (start - t0).days >= (n_weeks * 7) // 2
        s = late if is_late else strength

        nl = int(rng.choice([16, 17, 17, 17, 18]))
        a = nl // 2 + int(rng.integers(-1, 2))
        land_counts = np.zeros(n_land, dtype=int)
        land_counts[cpair[0]], land_counts[cpair[1]] = a, nl - a
        pool = np.flatnonzero(np.isin(spell_color, cpair))
        chosen = rng.choice(pool, 40 - nl, replace=False)
        spell_counts = np.zeros(n_spell, dtype=int)
        spell_counts[chosen] = 1
        deck = np.concatenate([land_counts, spell_counts])

        deck_logit = (
            0.10
            + s[chosen].sum()
            + (0.35 if spell_counts[syn_a] and spell_counts[syn_b] else 0.0)
            - 0.10 * (nl - 17) ** 2
            + skill
        )
        n_bucket = int(rng_skill.choice([5, 10, 50, 100, 500], p=[0.05, 0.2, 0.15, 0.5, 0.1]))
        wr_bucket = float(np.round(np.clip(0.60 + 0.25 * skill + rng_skill.normal(0, 0.03), 0.30, 0.84) / 0.02) * 0.02)
        deck_cards = np.repeat(np.arange(n_land + n_spell), deck)
        main_colors = "".join(sorted(COLORS[i] for i in cpair))

        for g in range(int(rng.integers(6, 19))):
            on_play = int(rng.integers(0, 2))
            won = int(rng.random() < 1 / (1 + np.exp(-(deck_logit + 0.30 * (on_play - 0.5)))))
            num_turns = 5 + int(rng.poisson(3 + 2 * won))  # leaky: depends on outcome
            perm = rng.permutation(deck_cards)
            hand = np.bincount(perm[:7], minlength=len(all_cards))
            drawn = np.bincount(perm[7 : 7 + max(num_turns - on_play, 0)], minlength=len(all_cards))
            recs.append(
                {
                    "draft_id": f"d{d:05d}",
                    "draft_time": start.strftime("%Y-%m-%d %H:%M:%S"),
                    "expansion": "SYN",
                    "event_type": "TradDraft",
                    "game_number": g % 3 + 1,
                    "game_time": (start + pd.Timedelta(minutes=25 * (g + 1))).strftime("%Y-%m-%d %H:%M:%S"),
                    "build_index": 0,
                    "match_number": g // 3 + 1,
                    "rank": RANKS[rank_i],
                    "user_n_games_bucket": n_bucket,
                    "user_game_win_rate_bucket": round(wr_bucket, 2),
                    "opp_rank": RANKS[int(rng.integers(0, 6))],
                    "main_colors": main_colors,
                    "splash_colors": "",
                    "on_play": bool(on_play),
                    "num_mulligans": int(rng.choice([0, 0, 0, 0, 1, 2])),
                    "opp_num_mulligans": int(rng.choice([0, 0, 0, 0, 1, 2])),
                    "opp_colors": "".join(sorted(COLORS[i] for i in rng.choice(5, 2, replace=False))),
                    "num_turns": num_turns,
                    "won": bool(won),
                }
            )
            deck_rows.append(deck)
            hand_rows.append(hand)
            drawn_rows.append(drawn)

    meta = pd.DataFrame(recs)
    n = len(meta)
    blocks = {
        "opening_hand_": np.array(hand_rows),
        "drawn_": np.array(drawn_rows),
        "tutored_": np.zeros((n, len(all_cards)), dtype=int),
        "deck_": np.array(deck_rows),
        "sideboard_": np.zeros((n, len(all_cards)), dtype=int),
    }
    card_frames = [
        pd.DataFrame(blocks[p], columns=[p + c for c in all_cards]) for p in PREFIXES
    ]
    df = pd.concat([meta] + card_frames, axis=1)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # real files are not sorted


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic_game_data.csv.gz"
    make_synthetic().to_csv(out, index=False)
    print("wrote", out)
