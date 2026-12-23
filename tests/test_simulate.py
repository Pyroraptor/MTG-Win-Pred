import numpy as np
import pytest
from scipy import sparse

from mtgwin.simulate import (HAND, binned, estimate_keep_policy, final_land_distribution, land_bin, land_pmf,
                             mulligan_distribution, policy_array, sample_hands_by_lands)


def test_land_pmf_sums_to_one_and_matches_mean():
    pmf = land_pmf(np.array([17.0, 16.0]), np.array([40.0, 40.0]))
    assert np.allclose(pmf.sum(axis=1), 1)
    assert np.allclose((pmf * np.arange(8)).sum(axis=1), [7 * 17 / 40, 7 * 16 / 40])


def test_recovers_known_keep_policy():
    rng = np.random.default_rng(0)
    n = 60000
    lands = rng.integers(15, 19, n)
    true_keep = np.array([[0.05, 0.6, 0.97, 0.99, 0.9, 0.3], [0.5, 0.9, 1, 1, 1, 0.8], [1] * 6])
    m_out = np.zeros(n, int)
    final = np.zeros(n, int)
    for i in range(n):
        for stage in range(3):
            k = rng.hypergeometric(lands[i], 40 - lands[i], HAND)
            if rng.random() < true_keep[stage][land_bin(k)] or stage == 2:
                m_out[i], final[i] = stage, k
                break
    pol = estimate_keep_policy(lands, np.full(n, 40), final, m_out)
    est = policy_array(pol)
    for stage in (0, 1):
        for b in range(2, 5):  # well-populated bins
            assert est[stage, b] == pytest.approx(true_keep[stage][b], abs=0.03)
    # predicted mulligan distribution matches the simulated one
    pb = binned(land_pmf(lands.astype(float), np.full(n, 40.0)))
    pm = mulligan_distribution(pb, est).mean(axis=0)
    assert pm == pytest.approx(np.bincount(m_out, minlength=3) / n, abs=0.01)
    assert np.allclose(final_land_distribution(pb, est).sum(axis=1), 1)


def test_stratified_hands_have_right_lands_and_size():
    rng = np.random.default_rng(1)
    counts = np.array([17, 5, 5, 5, 4, 4], dtype=np.float32)  # card 0 is the land
    deck = sparse.csr_matrix(counts[None, :])
    is_land = np.array([True, False, False, False, False, False])
    hands, ks = sample_hands_by_lands(deck, is_land, per_k=5, rng=rng)
    assert np.all(np.asarray(hands.sum(axis=1)).ravel() == HAND)
    assert np.array_equal(np.asarray(hands[:, 0].todense()).ravel().astype(int), ks)
    assert set(ks) == set(range(8))
    assert (hands.toarray() <= counts).all()
