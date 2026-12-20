import numpy as np
from scipy import sparse

from mtgwin.diagnostics import card_effects, noise_check, split_half_stability


def _make(n_clusters=2500, games=6, n_cards=120, effect=0.0, n_effect_cards=0, seed=0):
    """Random decks per cluster; outcomes share a cluster-level random effect (like player skill)."""
    rng = np.random.default_rng(seed)
    decks = (rng.random((n_clusters, n_cards)) < 0.12).astype(np.float32)
    cluster_effect = rng.normal(0, 0.12, n_clusters)  # shared within a draft
    rows, y, cl = [], [], []
    for c in range(n_clusters):
        base = 0.55 + cluster_effect[c] + effect * decks[c, :n_effect_cards].sum()
        p = np.clip(base, 0.02, 0.98)
        for _ in range(games):
            rows.append(decks[c])
            y.append(float(rng.random() < p))
            cl.append(c)
    return sparse.csr_matrix(np.array(rows)), np.array(y), np.array(cl)


def test_z_scores_are_calibrated_under_the_null():
    """With no card effects, the clustered z-scores should have spread near 1.

    A naive (unclustered) standard error would give spread well above 1 here, because
    outcomes within a draft are correlated.
    """
    deck, y, cl = _make()
    eff = card_effects(deck, y - y.mean(), cl, [f"c{i}" for i in range(deck.shape[1])], outcome=y)
    chk = noise_check(eff)
    assert chk["cards_tested"] > 100
    assert 0.8 < chk["sd_z"] < 1.25, chk


def test_planted_card_effects_are_detected():
    deck, y, cl = _make(effect=0.10, n_effect_cards=5, seed=1)
    eff = card_effects(deck, y - y.mean(), cl, [f"c{i}" for i in range(deck.shape[1])], outcome=y)
    top = eff.set_index("card").loc[[f"c{i}" for i in range(5)]]
    assert (top["z"] > 4).all(), top
    assert noise_check(eff)["sd_z"] > 1.3


def test_split_half_stability_separates_signal_from_noise():
    deck_n, y_n, cl_n = _make(seed=2)
    noise = split_half_stability(deck_n, y_n - y_n.mean(), cl_n, n_splits=20)
    deck_s, y_s, cl_s = _make(effect=0.06, n_effect_cards=40, seed=3)
    signal = split_half_stability(deck_s, y_s - y_s.mean(), cl_s, n_splits=20)
    assert abs(noise["mean_rank_corr"]) < 0.15, noise
    assert signal["mean_rank_corr"] > 0.25, signal
