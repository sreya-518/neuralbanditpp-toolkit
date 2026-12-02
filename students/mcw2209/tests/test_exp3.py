import numpy as np
import pytest

from bandits.exp3 import Exp3, sample_one, sample_rows


def assert_valid(p, gamma, M):
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-12)
    assert np.all(p >= gamma / M - 1e-15)


def test_initial_probs_uniform():
    e = Exp3(15, 0.1, n_instances=3)
    np.testing.assert_allclose(e.probs(), 1 / 15)


def test_update_matches_direct_formula():
    rng = np.random.default_rng(0)
    M, g = 5, 0.1
    e = Exp3(M, g)
    w = np.ones(M)
    for _ in range(200):
        p_direct = (1 - g) * w / w.sum() + g / M
        np.testing.assert_allclose(e.probs()[0], p_direct, rtol=1e-10)
        m = int(rng.integers(M))
        r = float(rng.random() < 0.3 + 0.1 * m)
        w[m] *= np.exp(g * r / (p_direct[m] * M))
        e.update(0, m, r, p_direct[m])


def test_probs_stay_valid_under_extreme_updates():
    M, g = 15, 0.1
    e = Exp3(M, g, n_instances=2)
    for _ in range(100_000):  # one expert rewarded every time at the minimum prob
        e.update(0, 3, 1.0, g / M)
    p = e.probs()
    assert_valid(p, g, M)
    assert p[0, 3] == pytest.approx(1 - g + g / M)
    np.testing.assert_allclose(p[1], 1 / M)  # other instance untouched


def test_zero_reward_does_not_change_weights():
    e = Exp3(4, 0.1)
    e.update(0, 2, 0.0, 0.25)
    np.testing.assert_allclose(e.probs(), 0.25)


def test_exp3_finds_best_expert():
    rng = np.random.default_rng(1)
    means = np.array([0.2, 0.5, 0.8, 0.4])
    e = Exp3(4, 0.1)
    for _ in range(5000):
        p = e.probs()
        m = int(e.sample(rng, p)[0])
        e.update(0, m, float(rng.random() < means[m]), p[0, m])
    assert e.probs()[0].argmax() == 2


def test_sampling_matches_probabilities():
    rng = np.random.default_rng(2)
    p = np.array([[0.1, 0.6, 0.3], [0.5, 0.0, 0.5]])
    draws = np.array([sample_rows(p, rng) for _ in range(20_000)])
    np.testing.assert_allclose(np.bincount(draws[:, 0], minlength=3) / 20_000, p[0], atol=0.015)
    assert np.all(draws[:, 1] != 1)
    one = np.bincount([sample_one(p[0], rng) for _ in range(20_000)], minlength=3) / 20_000
    np.testing.assert_allclose(one, p[0], atol=0.015)


def test_rejects_bad_gamma():
    with pytest.raises(ValueError):
        Exp3(3, 0.0)
