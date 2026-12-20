"""Is there any card signal here, or is it noise?

Per-card effects are estimated as the difference in mean outcome (or residual outcome,
after adjusting for skill) between games with and without the card in the deck. Games
within a draft share a deck and a player, so standard errors are clustered by draft.

If no card matters, the z-scores should look like draws from a standard normal: spread
near 1, about 4.6% beyond |2|. A spread clearly above 1 means real card-to-card differences.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr


def _binary(deck: sparse.spmatrix) -> sparse.csr_matrix:
    return (deck > 0).astype(np.float32).tocsr()


def _cluster_matrix(clusters) -> tuple[sparse.csr_matrix, np.ndarray, int]:
    codes, uniq = pd.factorize(pd.Series(np.asarray(clusters)))
    n = len(codes)
    m = sparse.csr_matrix((np.ones(n, dtype=np.float64), (codes, np.arange(n))), shape=(len(uniq), n))
    return m, codes, len(uniq)


def _slopes(xb: sparse.csr_matrix, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS slope of r on each card indicator, and the number of games containing the card."""
    n = xb.shape[0]
    rt = r - r.mean()
    m = np.asarray(xb.mean(axis=0)).ravel().astype(np.float64)
    ngc = np.asarray(xb.sum(axis=0)).ravel()
    sxx = n * m * (1 - m)
    sxr = np.asarray(xb.T @ rt).ravel() - m * rt.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.where(sxx > 0, sxr / sxx, np.nan)
    return beta, ngc


def card_effects(
    deck: sparse.spmatrix,
    resid,
    clusters,
    names: list[str],
    outcome=None,
    min_games: int = 50,
) -> pd.DataFrame:
    """Per-card effect on ``resid`` with draft-clustered standard errors and z-scores."""
    xb = _binary(deck)
    n = xb.shape[0]
    r = np.asarray(resid, dtype=np.float64)
    rt = r - r.mean()
    beta, ngc = _slopes(xb, r)
    m = np.asarray(xb.mean(axis=0)).ravel().astype(np.float64)
    sxx = n * m * (1 - m)

    cl, _, _k = _cluster_matrix(clusters)
    s1 = (cl @ xb).toarray()  # clusters x cards: games with the card
    a = (cl @ xb.multiply(rt[:, None]).tocsr()).toarray()  # sum of x * r within cluster
    rk = cl @ rt
    nk = np.asarray(cl.sum(axis=1)).ravel()
    beta0 = np.nan_to_num(beta)
    score = (a - m * rk[:, None]) - beta0 * (s1 * (1 - 2 * m) + nk[:, None] * m**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.where(sxx > 0, np.sqrt((score**2).sum(axis=0)) / sxx, np.nan)
        z = beta / se

    out = pd.DataFrame(
        {
            "card": names,
            "games_with_card": ngc.astype(int),
            "share_of_games": m,
            "effect": beta,
            "se": se,
            "z": z,
        }
    )
    if outcome is not None:
        y = np.asarray(outcome, dtype=np.float64)
        wins = np.asarray(xb.T @ y).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            out["win_rate_with_card"] = np.where(ngc > 0, wins / ngc, np.nan)
    out["testable"] = (ngc >= min_games) & ((n - ngc) >= min_games)
    return out.sort_values("z", ascending=False, key=lambda s: s.abs()).reset_index(drop=True)


def noise_check(effects: pd.DataFrame) -> dict:
    """Compare the z-score distribution with what pure noise would produce."""
    z = effects.loc[effects["testable"], "z"].dropna().to_numpy()
    return {
        "cards_tested": int(len(z)),
        "sd_z": float(np.std(z)) if len(z) else float("nan"),
        "mean_z_squared": float(np.mean(z**2)) if len(z) else float("nan"),
        "share_abs_z_gt_2": float(np.mean(np.abs(z) > 2)) if len(z) else float("nan"),
        "share_abs_z_gt_3": float(np.mean(np.abs(z) > 3)) if len(z) else float("nan"),
        "expected_share_gt_2_if_noise": 0.0455,
        "expected_share_gt_3_if_noise": 0.0027,
    }


def split_half_stability(
    deck: sparse.spmatrix, resid, clusters, n_splits: int = 40, seed: int = 0, min_games: int = 30
) -> dict:
    """Rank correlation of card effects between two random halves of the drafts.

    Real card effects replicate across halves (positive correlation). Pure noise gives about 0.
    """
    xb = _binary(deck)
    r = np.asarray(resid, dtype=np.float64)
    _, codes, k = _cluster_matrix(clusters)
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_splits):
        half = rng.random(k) < 0.5
        ra, rb = half[codes], ~half[codes]
        ba, na = _slopes(xb[ra], r[ra])
        bb, nb = _slopes(xb[rb], r[rb])
        ok = (na >= min_games) & (nb >= min_games) & np.isfinite(ba) & np.isfinite(bb)
        if ok.sum() >= 10:
            rhos.append(spearmanr(ba[ok], bb[ok]).statistic)
    rhos = np.array(rhos, dtype=float)
    return {
        "n_splits": int(len(rhos)),
        "mean_rank_corr": float(np.mean(rhos)) if len(rhos) else float("nan"),
        "p10": float(np.percentile(rhos, 10)) if len(rhos) else float("nan"),
        "p90": float(np.percentile(rhos, 90)) if len(rhos) else float("nan"),
    }
