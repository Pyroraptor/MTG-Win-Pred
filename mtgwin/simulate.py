"""Stage 1 simulator: from a decklist to a distribution over opening hands and mulligans.

Model of the opening: each stage draws seven random cards from the 40-card deck (London mulligan: a new
random seven each time). The player keeps with a probability that depends on the number of lands, else
mulligans. Because each stage is a uniformly random seven, the number of lands is hypergeometric, which lets us
estimate the keep policy from data without seeing rejected hands:

    keep_m(lands) = (kept hands at stage m with that many lands) / (expected hands drawn at stage m with that many lands)

where the expected count is the sum over games that reached stage m of the hypergeometric probability for that
game's deck. Stage 2 and later are treated as forced keeps (too few games to estimate).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import hypergeom

HAND = 7
N_BINS = 6  # lands: <=1, 2, 3, 4, 5, >=6
BIN_LABELS = ["<=1", "2", "3", "4", "5", ">=6"]
N_STAGES = 3  # mulligans 0, 1, 2+ ; stage 2 is a forced keep


def land_bin(k) -> np.ndarray:
    return np.clip(np.asarray(k), 1, 6) - 1


def land_pmf(deck_lands: np.ndarray, deck_size: np.ndarray) -> np.ndarray:
    """(n_games, 8): P(k lands among 7 random cards) for each deck."""
    ks = np.arange(HAND + 1)
    return hypergeom.pmf(ks[None, :], deck_size[:, None], deck_lands[:, None], HAND)


def binned(pmf: np.ndarray) -> np.ndarray:
    out = np.zeros((pmf.shape[0], N_BINS))
    for k in range(HAND + 1):
        out[:, land_bin(k)] += pmf[:, k]
    return out


def estimate_keep_policy(deck_lands, deck_size, hand_lands, mulligans) -> pd.DataFrame:
    """Keep probability by stage (0, 1) and land bin, with the counts behind each estimate."""
    pb = binned(land_pmf(np.asarray(deck_lands, float), np.asarray(deck_size, float)))
    m = np.asarray(mulligans)
    b = land_bin(np.asarray(hand_lands).astype(int))
    rows = []
    for stage in (0, 1):
        reached = m >= stage
        expected = pb[reached].sum(axis=0)
        kept = np.bincount(b[m == stage], minlength=N_BINS).astype(float) if stage < 2 else None
        for i in range(N_BINS):
            rate = kept[i] / expected[i] if expected[i] > 0 else np.nan
            rows.append({"stage": stage, "lands": BIN_LABELS[i], "kept": int(kept[i]), "expected_drawn": expected[i],
                         "keep_rate": float(np.clip(rate, 0, 1)) if np.isfinite(rate) else 1.0,
                         "raw_ratio": rate})
    return pd.DataFrame(rows)


def policy_array(policy: pd.DataFrame) -> np.ndarray:
    """(3, 6) keep probabilities; the last stage keeps everything."""
    keep = np.ones((N_STAGES, N_BINS))
    for stage in (0, 1):
        keep[stage] = policy[policy.stage == stage].sort_values("lands", key=lambda s: s.map(BIN_LABELS.index))["keep_rate"].to_numpy()
    return keep


def mulligan_distribution(pb: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """(n, 3): P(final mulligan count = 0, 1, 2+) for each deck."""
    r0 = (pb * (1 - keep[0])).sum(axis=1)
    r1 = (pb * (1 - keep[1])).sum(axis=1)
    return np.column_stack([1 - r0, r0 * (1 - r1), r0 * r1])


def final_land_distribution(pb: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """(n, 6): P(final seven has this many lands) under the policy."""
    r0 = (pb * (1 - keep[0])).sum(axis=1)
    r1 = (pb * (1 - keep[1])).sum(axis=1)
    return pb * keep[0] + r0[:, None] * pb * keep[1] + (r0 * r1)[:, None] * pb


def sample_hands_by_lands(deck_row: sparse.csr_matrix, is_land: np.ndarray, per_k: int, rng: np.random.Generator):
    """Hands of seven drawn from one deck, stratified by land count.

    Returns (hand_counts csr (n_hands x cards), k for each hand). For every k from 0..7 that the deck can produce,
    ``per_k`` hands with exactly k lands and 7-k nonlands, each drawn uniformly without replacement.
    """
    idx = deck_row.indices
    cnt = deck_row.data.astype(int)
    slots = np.repeat(idx, cnt)
    land_slots, non_slots = slots[is_land[slots]], slots[~is_land[slots]]
    rows, cols, ks = [], [], []
    h = 0
    for k in range(HAND + 1):
        if k > len(land_slots) or HAND - k > len(non_slots):
            continue
        for _ in range(per_k):
            pick = np.concatenate([rng.choice(land_slots, k, replace=False), rng.choice(non_slots, HAND - k, replace=False)])
            rows += [h] * HAND
            cols += pick.tolist()
            ks.append(k)
            h += 1
    mat = sparse.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(h, deck_row.shape[1])).tocsr()
    return mat, np.array(ks)
