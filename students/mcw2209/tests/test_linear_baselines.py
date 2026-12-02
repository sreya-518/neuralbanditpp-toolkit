import math

import numpy as np
import pandas as pd
import pytest

from bandits import make_bandit
from bandits.banditron import Banditron
from bandits.lints import LinTS, theory_v
from bandits.linucb import LinUCB, alpha_from_delta

D, K = 15, 4


def sparse_x(rng, nnz=4):
    x = np.zeros(D, dtype=np.float32)
    x[rng.choice(D, nnz, replace=False)] = rng.uniform(0.5, 1.5, nnz)
    return x


# ---------------------------------------------------------------- ridge state


def test_sherman_morrison_matches_exact_inverse_and_solution():
    rng = np.random.default_rng(0)
    m = LinUCB(D, K, rng, refresh_every=10**9)  # no refresh: test SM alone
    X, arms, R = [], [], []
    for _ in range(3000):
        x, k, r = sparse_x(rng), int(rng.integers(K)), float(rng.random() < 0.4)
        m.update(x, k, r)
        X.append(x), arms.append(k), R.append(r)
    X, arms, R = np.array(X, dtype=np.float64), np.array(arms), np.array(R)
    for k in range(K):
        Xk = X[arms == k]
        A = np.eye(D) + Xk.T @ Xk
        np.testing.assert_allclose(m.A[k], A, atol=1e-9)
        np.testing.assert_allclose(m.A_inv[k], np.linalg.inv(A), atol=1e-10)
        np.testing.assert_allclose(m.theta[k], np.linalg.solve(A, Xk.T @ R[arms == k]), atol=1e-9)


def test_refresh_recomputes_inverse():
    rng = np.random.default_rng(1)
    m = LinUCB(D, K, rng, refresh_every=5)
    for _ in range(50):
        m.update(sparse_x(rng), 0, 1.0)
    np.testing.assert_allclose(m.A_inv[0], np.linalg.inv(m.A[0]), atol=1e-12)


def test_mean_and_var_match_dense():
    rng = np.random.default_rng(2)
    m = LinUCB(D, K, rng)
    for _ in range(200):
        m.update(sparse_x(rng), int(rng.integers(K)), float(rng.random() < 0.5))
    x = sparse_x(rng).astype(np.float64)
    mean, var = m.mean_and_var(x)
    np.testing.assert_allclose(mean, m.theta @ x)
    np.testing.assert_allclose(var, np.einsum("i,kij,j->k", x, m.A_inv, x))


# -------------------------------------------------------------------- LinUCB


def test_linucb_alpha_formula_and_argmax():
    assert alpha_from_delta(0.05) == pytest.approx(1 + math.sqrt(math.log(40) / 2))
    rng = np.random.default_rng(3)
    m = LinUCB(D, K, rng, alpha=0.7)
    for _ in range(300):
        x = sparse_x(rng)
        arm, prob = m.select(x)
        mean, var = m.mean_and_var(x)
        ucb = mean + 0.7 * np.sqrt(var)
        assert ucb[arm] == ucb.max() and prob == 1.0  # ties are broken at random
        m.update(x, arm, float(rng.random() < 0.3 + 0.1 * arm), prob)


def test_linucb_learns_linear_rewards():
    rng = np.random.default_rng(4)
    theta = rng.normal(size=(K, D))
    m = LinUCB(D, K, rng)
    hits = []
    for t in range(4000):
        x = sparse_x(rng)
        arm, p = m.select(x)
        best = int(np.argmax(theta @ x))
        m.update(x, arm, float(theta[arm] @ x + rng.normal(0, 0.1)), p)
        hits.append(arm == best)
    assert np.mean(hits[-1000:]) > 0.9


# ----------------------------------------------------------------- linear TS


def test_theory_v_value():
    v = theory_v(94, 2_500_000, R=1.0, delta=0.05)
    assert v == pytest.approx(math.sqrt(24 * math.log(2_500_000) * 94 * math.log(20)))


def test_lints_score_distribution():
    rng = np.random.default_rng(5)
    m = LinTS(D, K, rng, v=0.8)
    for _ in range(100):
        m.update(sparse_x(rng), int(rng.integers(K)), float(rng.random() < 0.5))
    x = sparse_x(rng)
    mean, var = m.mean_and_var(x)
    z = np.array([rng.standard_normal(K) for _ in range(20000)])
    s = mean + 0.8 * np.sqrt(var) * z
    np.testing.assert_allclose(s.mean(0), mean, atol=4 * 0.8 * np.sqrt(var.max() / 20000))
    np.testing.assert_allclose(s.var(0), 0.64 * var, rtol=0.05)
    arm, prob = m.select(x)
    assert 0 <= arm < K and math.isnan(prob)


# ---------------------------------------------------------------- Banditron


def test_banditron_probs_sum_to_one():
    rng = np.random.default_rng(6)
    b = Banditron(D, K, rng, gamma=0.1)
    b.W = rng.normal(size=(K, D))
    p, y_hat = b.probs(sparse_x(rng))
    assert p.sum() == pytest.approx(1) and p[y_hat] == pytest.approx(0.9 + 0.1 / K)


def test_banditron_update_unbiased():
    """E over y_tilde of the Banditron update = full-info update x(1[r=y] - 1[r=y_hat])."""
    rng = np.random.default_rng(7)
    b = Banditron(D, K, rng, gamma=0.2)
    b.W = rng.normal(size=(K, D))
    x = sparse_x(rng)
    y = 2
    p, y_hat = b.probs(x)
    expected = np.zeros_like(b.W)
    for a in range(K):
        c = Banditron(D, K, rng, gamma=0.2)
        c.W = b.W.copy()
        c._y_hat = y_hat
        c.update(x, a, float(a == y), p[a])
        expected += p[a] * (c.W - b.W)
    full = np.zeros_like(b.W)
    full[y] += x
    full[y_hat] -= x
    np.testing.assert_allclose(expected, full, atol=1e-12)


# --------------------------------------------------------------- smoke runs


def _toy_data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 94), dtype=np.uint8)
    for i in range(n):
        X[i, rng.choice(94, 12, replace=False)] = 1
    return X, ((X[:, :7].argmax(1) + X[:, 7]) % 7).astype(np.int64)


@pytest.mark.parametrize("algo,params", [
    ("linucb", {}), ("lints", {"v": 0.5}), ("lints", {"v": "theory"}), ("banditron", {"gamma": 0.005}),
])
def test_smoke_run(algo, params, tmp_path):
    from run import run

    cfg = {"name": f"smoke_{algo}", "algorithm": algo, "params": params,
           "env": {"horizon": 3000, "drift_every": 1000, "data": None}, "log_every": 500}
    rec = run(cfg, seed=0, out_dir=tmp_path, data=_toy_data(), verbose=False)
    df = pd.read_csv(tmp_path / cfg["name"] / "0.csv")
    assert len(df) == 6 and df.cumulative_reward.iloc[-1] == rec["summary"]["cumulative_reward"]


def test_registry_has_baselines():
    for name in ("linucb", "lints", "banditron"):
        make_bandit(name, 94, 7, np.random.default_rng(0))
