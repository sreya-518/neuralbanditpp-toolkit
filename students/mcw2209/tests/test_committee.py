import numpy as np
import pandas as pd
import pytest

from bandits import make_bandit
from bandits.committee import model_grid
from bandits.nb2 import NeuralBandit2
from bandits.nb3 import NeuralBandit3

D, K = 20, 5
SMALL = dict(hidden=[1, 3], lr=[0.1, 1.0])


def sparse_x(rng):
    x = np.zeros(D, dtype=np.float32)
    x[rng.choice(D, 4, replace=False)] = 1
    return x


def test_model_grid_is_product():
    h, l = model_grid([1, 5, 25, 50, 100], [0.01, 0.1, 1.0])
    assert len(h) == 15 and h[:3] == [1, 1, 1] and l[:3] == [0.01, 0.1, 1.0]
    assert model_grid(7, 0.5) == ([7], [0.5])


@pytest.mark.parametrize("cls", [NeuralBandit2, NeuralBandit3])
def test_default_is_paper_grid(cls):
    b = cls(94, 7, np.random.default_rng(0))
    assert b.M == 15 and b.bank.H == 3 * (1 + 5 + 25 + 50 + 100)
    assert b.exp3.I == (1 if cls is NeuralBandit2 else 7)


def test_nb2_arm_probs_sum_to_one_and_match_select():
    rng = np.random.default_rng(1)
    b = NeuralBandit2(D, K, rng, gamma=0.1, **SMALL)
    for _ in range(50):
        x = sparse_x(rng)
        p = b.arm_probs(x)
        assert p.sum() == pytest.approx(1.0) and np.all(p > 0)
        arm, prob = b.select(x)
        assert prob == pytest.approx(p[arm])
        b.update(x, arm, float(rng.random() < 0.5), prob)


def test_nb2_marginal_matches_sampling():
    rng = np.random.default_rng(2)
    b = NeuralBandit2(D, K, rng, gamma=0.3, gamma_model=0.5, **SMALL)
    x = sparse_x(rng)
    p = b.arm_probs(x)
    counts = np.bincount([b.select(x)[0] for _ in range(20_000)], minlength=K) / 20_000
    np.testing.assert_allclose(counts, p, atol=0.015)


def test_nb3_probs_valid():
    rng = np.random.default_rng(3)
    b = NeuralBandit3(D, K, rng, gamma=0.1, **SMALL)
    for _ in range(50):
        x = sparse_x(rng)
        arm, prob = b.select(x)
        assert 0.1 / K - 1e-12 <= prob <= 1
        b.update(x, arm, 1.0, prob)
        p = b.exp3.probs()
        np.testing.assert_allclose(p.sum(1), 1.0)


@pytest.mark.parametrize("cls", [NeuralBandit2, NeuralBandit3])
def test_every_model_updates_played_arm_only(cls):
    rng = np.random.default_rng(4)
    b = cls(D, K, rng, **SMALL)
    x = sparse_x(rng)
    arm, prob = b.select(x)
    W2 = b.bank.W2.copy()
    b.update(x, arm, 1.0, prob)
    changed = b.bank.W2 != W2  # (K, H)
    assert np.all(changed[arm])  # every hidden unit of every model, played arm
    assert not np.any(np.delete(changed, arm, axis=0))


def test_nb2_updates_sampled_model_exp3():
    rng = np.random.default_rng(5)
    b = NeuralBandit2(D, K, rng, **SMALL)
    x = sparse_x(rng)
    arm, prob = b.select(x)
    m = b._last[0]
    b.update(x, arm, 1.0, prob)
    lw = b.exp3.logw[0]
    assert lw[m] == 0 and np.all(np.delete(lw, m) < 0)  # re-centred: m is max


def test_nb3_updates_only_played_arms_exp3():
    rng = np.random.default_rng(6)
    b = NeuralBandit3(D, K, rng, **SMALL)
    x = sparse_x(rng)
    arm, prob = b.select(x)
    m = b._last[0][arm]
    b.update(x, arm, 1.0, prob)
    lw = b.exp3.logw
    assert np.all(np.delete(lw, arm, axis=0) == 0)
    assert lw[arm, m] == 0 and np.all(np.delete(lw[arm], m) < 0)


@pytest.mark.parametrize("iw_prob", ["model", "mixture"])
def test_iw_prob_choice_sets_per_model_scale(iw_prob, monkeypatch):
    rng = np.random.default_rng(7)
    b = NeuralBandit2(D, K, rng, gamma=0.2, importance_weighting=True, iw_prob=iw_prob, **SMALL)
    x = sparse_x(rng)
    arm, prob = b.select(x)
    pm = b._last[2]
    seen = {}
    monkeypatch.setattr(b.bank, "update", lambda x, a, r, s: seen.setdefault("s", s))
    b.update(x, arm, 1.0, prob)
    expect = 1 / pm[:, arm] if iw_prob == "model" else np.full(b.M, 1 / prob)
    np.testing.assert_allclose(seen["s"], expect)


# ---------------------------------------------------------------- smoke runs


def _toy_data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 94), dtype=np.uint8)
    for i in range(n):
        X[i, rng.choice(94, 12, replace=False)] = 1
    return X, ((X[:, :7].argmax(1) + X[:, 7]) % 7).astype(np.int64)


@pytest.mark.parametrize("algo", ["nb2", "nb3"])
def test_smoke_run(algo, tmp_path):
    from run import run

    cfg = {
        "name": f"smoke_{algo}",
        "algorithm": algo,
        "params": {"hidden": [1, 5], "lr": [0.1, 1.0]},
        "env": {"horizon": 2000, "drift_every": 1000, "data": None},
        "log_every": 500,
    }
    run(cfg, seed=0, out_dir=tmp_path, data=_toy_data(), verbose=False)
    df = pd.read_csv(tmp_path / cfg["name"] / "0.csv")
    n_w = 4 * (1 if algo == "nb2" else 7)
    w = df[[f"exp3_w_{i}" for i in range(n_w)]].to_numpy()
    assert len(df) == 4 and np.all(np.isfinite(w))
    np.testing.assert_allclose(w.reshape(4, -1, 4).sum(-1), 1.0)


def test_registry_has_committees():
    for name in ("nb2", "nb3"):
        assert make_bandit(name, 94, 7, np.random.default_rng(0), hidden=[2], lr=[0.1]).M == 1
