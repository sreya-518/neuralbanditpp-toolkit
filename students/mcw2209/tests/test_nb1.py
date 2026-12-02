import json

import numpy as np
import pandas as pd
import pytest

from bandits import make_bandit
from bandits.base import epsilon_greedy_probs
from bandits.mlp_bank import MLPBank, sigmoid
from bandits.nb1 import NeuralBandit1

D, K = 12, 4


def sparse_x(rng, d=D, nnz=4):
    x = np.zeros(d, dtype=np.float32)
    x[rng.choice(d, nnz, replace=False)] = 1
    return x


def snapshot(bank):
    return {n: getattr(bank, n).copy() for n in ("W1", "W2", "b1", "b2")}


def delta(bank, before):
    return {n: getattr(bank, n) - before[n] for n in before}


# ------------------------------------------------------------- exploration


@pytest.mark.parametrize("gamma", [0.0, 0.005, 0.1, 0.5, 1.0])
def test_probs_sum_to_one_and_follow_formula(gamma):
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = rng.random(7)
        p, best = epsilon_greedy_probs(s, gamma)
        assert p.sum() == pytest.approx(1.0)
        assert np.all(p >= 0)
        assert best == np.argmax(s)
        assert p[best] == pytest.approx(1 - gamma + gamma / 7)
        assert np.allclose(np.delete(p, best), gamma / 7)


def test_nb1_select_returns_consistent_prob():
    rng = np.random.default_rng(1)
    b = NeuralBandit1(D, K, rng, hidden=5, gamma=0.2)
    for _ in range(100):
        x = sparse_x(rng)
        p = b.probs(x)
        arm, prob = b.select(x)
        assert prob == pytest.approx(p[arm])
        assert p.sum() == pytest.approx(1.0)


def test_sigmoid_is_stable():
    z = np.array([-1e4, -50, 0, 50, 1e4])
    s = sigmoid(z)
    assert np.all(np.isfinite(s)) and s[0] == 0 and s[2] == 0.5 and s[-1] == 1


# ------------------------------------------------------------ backprop


@pytest.mark.parametrize("bias", [False, True])
def test_update_matches_finite_difference_gradient(bias):
    rng = np.random.default_rng(2)
    bank = MLPBank(D, K, [1, 3, 5], [0.1, 0.2, 0.3], rng, bias=bias)
    x = sparse_x(rng, nnz=5) * rng.uniform(0.5, 2, D).astype(np.float32)  # non-binary too
    arm, r = 2, 1.0
    scale = 3.0
    rewards = np.zeros(K)
    rewards[arm] = r

    def total_loss():
        return bank.loss(x, rewards)[:, arm]  # per model, (M,)

    # numerical gradient of each model's loss wrt arm `arm` params
    eps = 1e-6
    num = {}
    names = ["W1", "W2"] + (["b1", "b2"] if bias else [])
    for n in names:
        P = getattr(bank, n)[arm]
        g = np.zeros_like(P)
        for idx in np.ndindex(P.shape):
            old = P[idx]
            P[idx] = old + eps
            lp = total_loss().sum()
            P[idx] = old - eps
            lm = total_loss().sum()
            P[idx] = old
            g[idx] = (lp - lm) / (2 * eps)
        num[n] = g

    before = snapshot(bank)
    bank.forward(x)
    bank.update(x, arm, r, scale)
    d = delta(bank, before)

    # per-parameter learning rate: lr of the owning model * scale
    lr_h = bank.lrs[bank.seg] * scale
    np.testing.assert_allclose(-d["W1"][arm] / lr_h[:, None], num["W1"], atol=1e-7)
    np.testing.assert_allclose(-d["W2"][arm] / lr_h, num["W2"], atol=1e-7)
    if bias:
        np.testing.assert_allclose(-d["b1"][arm] / lr_h, num["b1"], atol=1e-7)
        np.testing.assert_allclose(-d["b2"][arm] / (bank.lrs * scale), num["b2"], atol=1e-7)


def test_update_only_touches_played_arm_and_active_inputs():
    rng = np.random.default_rng(3)
    bank = MLPBank(D, K, [4, 2], [0.5, 0.5], rng)
    x = sparse_x(rng)
    before = snapshot(bank)
    bank.update(x, 1, 1.0, 10.0)
    d = delta(bank, before)
    for k in range(K):
        changed = np.any(d["W1"][k] != 0) or np.any(d["W2"][k] != 0)
        assert changed == (k == 1)
    assert np.all(d["W1"][1][:, x == 0] == 0)


def test_multi_model_bank_equals_independent_banks():
    rng = np.random.default_rng(4)
    sizes, lrs = [1, 3, 6], [0.01, 0.1, 1.0]
    big = MLPBank(D, K, sizes, lrs, rng)
    smalls = []
    for m, (c, lr) in enumerate(zip(sizes, lrs)):
        s = MLPBank(D, K, [c], [lr], rng)
        sl = slice(big.starts[m], big.starts[m] + c)
        s.W1[:] = big.W1[:, sl]
        s.W2[:] = big.W2[:, sl]
        smalls.append(s)
    for _ in range(200):
        x = sparse_x(rng)
        out = big.forward(x)
        for m, s in enumerate(smalls):
            np.testing.assert_allclose(out[m], s.forward(x)[0], rtol=1e-12)
        arm, r = int(rng.integers(K)), float(rng.random() < 0.5)
        scale = rng.uniform(1, 5, 3)
        big.update(x, arm, r, scale)
        for m, s in enumerate(smalls):
            s.update(x, arm, r, scale[m])
    for m, s in enumerate(smalls):
        sl = slice(big.starts[m], big.starts[m] + sizes[m])
        np.testing.assert_allclose(big.W1[:, sl], s.W1, rtol=1e-10)


# --------------------------------------------------- Theorem 1 (unbiased IW)


def _iw_setup(gamma, seed=5):
    rng = np.random.default_rng(seed)
    b = NeuralBandit1(D, K, rng, hidden=3, lr=0.1, gamma=gamma)
    x = sparse_x(rng)
    y = np.array([0.0, 1.0, 0.0, 0.0])  # full reward vector
    return b, x, y


def _full_info_delta(b, x, y):
    """Delta of the full-information update: every arm k updated with y_k, unweighted."""
    total = {n: np.zeros_like(v) for n, v in snapshot(b.bank).items()}
    for k in range(K):
        bank = _clone(b.bank)
        before = snapshot(bank)
        bank.update(x, k, y[k], 1.0)
        for n, v in delta(bank, before).items():
            total[n] += v
    return total


def _clone(bank):
    c = MLPBank.__new__(MLPBank)
    c.__dict__ = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in bank.__dict__.items()}
    c._x = None
    return c


@pytest.mark.parametrize("gamma", [0.005, 0.1, 0.5])
def test_iw_update_unbiased_exact(gamma):
    """E_k~P[ IW update ] = full-information update (Theorem 1), by enumeration."""
    b, x, y = _iw_setup(gamma)
    p = b.probs(x)
    expected = {n: np.zeros_like(v) for n, v in snapshot(b.bank).items()}
    for k in range(K):
        bank = _clone(b.bank)
        before = snapshot(bank)
        bank.update(x, k, y[k], 1.0 / p[k])
        for n, v in delta(bank, before).items():
            expected[n] += p[k] * v
    full = _full_info_delta(b, x, y)
    for n in ("W1", "W2"):
        np.testing.assert_allclose(expected[n], full[n], rtol=1e-10, atol=1e-14)


def test_iw_update_unbiased_monte_carlo_and_unweighted_is_biased():
    """Sample arms with NB1.select; the average IW update converges to the full-info one."""
    gamma, n = 0.5, 40_000
    b, x, y = _iw_setup(gamma)
    full = _full_info_delta(b, x, y)["W2"]
    acc_iw = np.zeros_like(full)
    acc_raw = np.zeros_like(full)
    for _ in range(n):
        arm, prob = b.select(x)
        for scale, acc in ((1.0 / prob, acc_iw), (1.0, acc_raw)):
            bank = _clone(b.bank)
            before = bank.W2.copy()
            bank.update(x, arm, y[arm], scale)
            acc += bank.W2 - before
    mc_iw, mc_raw = acc_iw / n, acc_raw / n
    scale_ref = np.abs(full).max()
    assert np.abs(mc_iw - full).max() < 0.05 * scale_ref
    assert np.abs(mc_raw - full).max() > 0.2 * scale_ref


# ----------------------------------------------------------------- smoke run


def _toy_data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 94), dtype=np.uint8)
    for i in range(n):
        X[i, rng.choice(94, 12, replace=False)] = 1
    y = (X[:, :7].argmax(1) + X[:, 7]) % 7  # learnable labels
    return X, y.astype(np.int64)


def _cfg(horizon=3000, drift=1000):
    return {
        "name": "smoke_nb1",
        "algorithm": "nb1",
        "params": {"hidden": 5, "lr": 0.1, "gamma": 0.005},
        "env": {"horizon": horizon, "drift_every": drift, "data": None},
        "log_every": 500,
    }


def test_smoke_run_writes_results(tmp_path):
    from run import run

    rec = run(_cfg(), seed=0, out_dir=tmp_path, data=_toy_data(), verbose=False)
    df = pd.read_csv(tmp_path / "smoke_nb1" / "0.csv")
    meta = json.loads((tmp_path / "smoke_nb1" / "0.json").read_text())
    assert list(df.step) == list(range(500, 3001, 500))
    assert meta["config"]["algorithm"] == "nb1" and "commit" in meta["git"]
    assert len(rec["summary"]["recovery_times"]) == 2


def test_run_is_deterministic_given_seed():
    from run import run

    data = _toy_data()
    a = run(_cfg(), seed=7, out_dir=None, data=data, verbose=False)
    b = run(_cfg(), seed=7, out_dir=None, data=data, verbose=False)
    c = run(_cfg(), seed=8, out_dir=None, data=data, verbose=False)
    assert a["summary"]["cumulative_reward"] == b["summary"]["cumulative_reward"]
    assert a["offset"] == b["offset"]
    assert a["offset"] != c["offset"]


def test_make_bandit_registry():
    b = make_bandit("nb1", 94, 7, np.random.default_rng(0), hidden=2)
    assert isinstance(b, NeuralBandit1)
    with pytest.raises(KeyError):
        make_bandit("nope", 94, 7, np.random.default_rng(0))


def test_iw_scale_modes():
    from bandits.base import iw_scale_fn

    p = np.array([0.995, 0.1, 0.005 / 7])
    np.testing.assert_allclose(iw_scale_fn(True)(p), 1 / p)
    np.testing.assert_allclose(iw_scale_fn("false")(p), 1.0)
    np.testing.assert_allclose(iw_scale_fn("clipped", 10)(p), [1 / 0.995, 10, 10])
    with pytest.raises(ValueError):
        iw_scale_fn("sometimes")
