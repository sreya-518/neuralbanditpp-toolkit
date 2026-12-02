import itertools
import math

import numpy as np
import pytest

from bandits import make_bandit
from bandits.mlp_bank import MLPBank
from bandits.nbpp import PPBank, activation_fns, lr_factor, make_bank

D, K = 12, 3
SIZES, LRS = [1, 3, 4], [0.1, 0.2, 0.3]


def sparse_x(rng, nnz=4):
    x = np.zeros(D, dtype=np.float32)
    x[rng.choice(D, nnz, replace=False)] = rng.uniform(0.5, 1.5, nnz)
    return x


def snap(bank, names):
    return {n: getattr(bank, n).copy() for n in names}


# ------------------------------------------------------ equivalence to original


@pytest.mark.parametrize("bias", [False, True])
def test_defaults_reproduce_mlpbank_exactly(bias):
    a = MLPBank(D, K, SIZES, LRS, np.random.default_rng(0), bias=bias)
    b = PPBank(D, K, SIZES, LRS, np.random.default_rng(0), bias=bias)
    rng = np.random.default_rng(1)
    for _ in range(300):
        x = sparse_x(rng)
        np.testing.assert_allclose(a.forward(x), b.forward(x), rtol=1e-12)
        arm, r, s = int(rng.integers(K)), float(rng.random() < 0.5), rng.uniform(1, 20, 3)
        a.update(x, arm, r, s)
        b.update(x, arm, r, s)
    for n in ("W1", "W2", "b1", "b2"):
        np.testing.assert_allclose(getattr(a, n), getattr(b, n), rtol=1e-10, atol=1e-14)


def test_make_bank_dispatch():
    rng = np.random.default_rng(0)
    assert isinstance(make_bank(D, K, [2], [0.1], rng), MLPBank)
    assert isinstance(make_bank(D, K, [2], [0.1], rng, net={"optimizer": "adam"}), PPBank)


# ---------------------------------------------------------- gradient checks


@pytest.mark.parametrize("act,norm,bias", list(itertools.product(
    ["sigmoid", "relu", "gelu"], ["none", "layernorm"], [False, True])))
def test_gradients_match_finite_differences(act, norm, bias):
    rng = np.random.default_rng(2)
    bank = PPBank(D, K, SIZES, LRS, rng, bias=bias, norm=norm, activation=act)
    if norm == "layernorm":  # move LN params off their init so the check is non-trivial
        bank.g += rng.normal(0, 0.3, bank.g.shape)
        bank.beta += rng.normal(0, 0.3, bank.beta.shape)
    x = sparse_x(rng, nnz=5)
    arm, r = 1, 1.0
    scale = np.array([2.0, 3.0, 0.5])
    rewards = np.zeros(K)
    rewards[arm] = r

    def L():
        return (bank.loss(x, rewards)[:, arm] * scale).sum()

    eps = 1e-6
    names = bank.trainable
    num = {}
    for n in names:
        P = getattr(bank, n)[arm]
        g = np.zeros_like(P)
        for idx in np.ndindex(P.shape):
            old = P[idx]
            P[idx] = old + eps
            lp = L()
            P[idx] = old - eps
            lm = L()
            P[idx] = old
            g[idx] = (lp - lm) / (2 * eps)
        num[n] = g

    before = snap(bank, names)
    bank.update(x, arm, r, scale)
    lr_h = bank.lrs[bank.seg]
    lr_of = {"W1": lr_h[:, None], "W2": lr_h, "b1": lr_h, "b2": bank.lrs, "g": lr_h, "beta": lr_h}
    for n in names:
        analytic = -(getattr(bank, n)[arm] - before[n][arm]) / lr_of[n]
        np.testing.assert_allclose(analytic, num[n], atol=2e-6, err_msg=n)


@pytest.mark.parametrize("name", ["sigmoid", "relu", "gelu"])
def test_activation_derivatives(name):
    f, df = activation_fns(name)
    z = np.array([-3.0, -0.7, -0.1, 0.2, 0.9, 2.5])
    num = (f(z + 1e-6) - f(z - 1e-6)) / 2e-6
    np.testing.assert_allclose(df(z, f(z)), num, atol=1e-6)


def test_layernorm_skipped_for_single_unit_models():
    bank = PPBank(D, K, [1, 4], [0.1, 0.1], np.random.default_rng(3), norm="layernorm")
    x = sparse_x(np.random.default_rng(4))
    ref = PPBank(D, K, [1, 4], [0.1, 0.1], np.random.default_rng(3))
    # model 0 (1 unit) behaves exactly like the un-normalized network
    np.testing.assert_allclose(bank.forward(x)[0], ref.forward(x)[0])
    assert not np.allclose(bank.forward(x)[1], ref.forward(x)[1])


# ----------------------------------------------------------------- optimizers


def test_adam_first_step_is_lr_times_sign_and_ignores_scale():
    """m_hat / sqrt(v_hat) = g / |g| at step 1, so the IW scale cancels."""
    outs = []
    for scale in (1.0, 1400.0):
        bank = PPBank(D, K, [3], [1e-3], np.random.default_rng(5), optimizer="adam", eps=1e-12)
        x = sparse_x(np.random.default_rng(6))
        W2 = bank.W2.copy()
        bank.update(x, 0, 1.0, scale)
        outs.append(bank.W2[0] - W2[0])
    np.testing.assert_allclose(np.abs(outs[0]), 1e-3, rtol=1e-6)
    np.testing.assert_allclose(outs[0], outs[1], rtol=1e-6)


def test_adam_is_dense_over_played_arm_only():
    rng = np.random.default_rng(7)
    bank = PPBank(D, K, [3], [1e-2], rng, optimizer="adam")
    x1 = np.zeros(D, dtype=np.float32)
    x1[[0, 1]] = 1
    x2 = np.zeros(D, dtype=np.float32)
    x2[[2, 3]] = 1
    W1 = bank.W1.copy()
    bank.update(x1, 0, 1.0, 1.0)
    d = bank.W1 - W1
    assert np.all(d[0][:, [0, 1]] != 0) and np.all(d[0][:, 2:] == 0) and np.all(d[1:] == 0)
    W1 = bank.W1.copy()
    bank.update(x2, 0, 1.0, 1.0)
    d = bank.W1 - W1
    assert np.all(d[0][:, [0, 1]] != 0)  # momentum keeps moving inactive columns
    assert bank.arm_steps.tolist() == [2, 0, 0]


def test_adamw_decoupled_decay_on_weights_only():
    rng = np.random.default_rng(8)
    bank = PPBank(D, K, [3], [0.1], rng, optimizer="adamw", weight_decay=0.5, bias=True)
    x = np.zeros(D, dtype=np.float32)
    x[0] = 1
    W1 = bank.W1.copy()
    b1 = bank.b1.copy()
    bank.update(x, 0, 1.0, 1.0)
    # inactive columns: zero grad and zero moments, so only the decay acts
    np.testing.assert_allclose(bank.W1[0][:, 1:], W1[0][:, 1:] * (1 - 0.1 * 0.5))
    assert np.all(np.abs(np.abs(bank.b1[0] - b1[0]) - 0.1) < 1e-6)  # pure Adam step, no decay


def test_sgd_weight_decay_is_l2():
    rng = np.random.default_rng(9)
    bank = PPBank(D, K, [2], [0.1], rng, weight_decay=0.2)
    x = np.zeros(D, dtype=np.float32)
    x[0] = 1
    W1 = bank.W1.copy()
    bank.update(x, 0, 1.0, 1.0)
    np.testing.assert_allclose(bank.W1[0][:, 1:], W1[0][:, 1:] * (1 - 0.1 * 0.2))


def test_lr_schedules():
    assert lr_factor("none", 10**6, None, 1) == 1
    assert lr_factor("cosine", 0, 100, 1) == 1
    assert lr_factor("cosine", 50, 100, 1) == pytest.approx(0.5)
    assert lr_factor("cosine", 100, 100, 1) == pytest.approx(0.0)
    assert lr_factor("cosine", 500, 100, 1) == pytest.approx(0.0)
    assert lr_factor("inverse_sqrt", 0, None, 10) == 1
    assert lr_factor("inverse_sqrt", 30, None, 10) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        PPBank(D, K, [2], [0.1], np.random.default_rng(0), lr_schedule="cosine")


def test_schedule_scales_sgd_step():
    x = sparse_x(np.random.default_rng(10))
    deltas = []
    for sched in ("none", "inverse_sqrt"):
        bank = PPBank(D, K, [2], [0.1], np.random.default_rng(11), lr_schedule=sched, schedule_tau=1.0)
        bank.t = 3  # factor 1/sqrt(4) = 0.5
        W2 = bank.W2.copy()
        bank.update(x, 0, 1.0, 1.0)
        deltas.append(bank.W2 - W2)
    np.testing.assert_allclose(deltas[1], 0.5 * deltas[0])


# -------------------------------------------------------------------- dropout


def test_dropout_train_only_and_masks_gradients():
    rng = np.random.default_rng(12)
    bank = PPBank(D, K, [50], [0.1], rng, dropout=0.5)
    x = sparse_x(rng)
    np.testing.assert_array_equal(bank.forward(x), bank.forward(x))  # eval is deterministic
    W2 = bank.W2.copy()
    bank.update(x, 0, 1.0, 1.0)
    changed = bank.W2[0] != W2[0]
    assert 10 < changed.sum() < 40  # roughly half the units dropped


def test_rejects_bad_options():
    rng = np.random.default_rng(0)
    for kw in ({"optimizer": "rmsprop"}, {"norm": "batchnorm"}, {"dropout": 1.0}, {"activation": "tanh"},
               {"lr_schedule": "step"}):
        with pytest.raises(ValueError):
            PPBank(D, K, [2], [0.1], rng, **kw)


# ----------------------------------------------------------------- smoke runs

FULL = {"optimizer": "adamw", "weight_decay": 0.01, "lr_schedule": "inverse_sqrt", "norm": "layernorm",
        "dropout": 0.1, "activation": "gelu"}


def _toy_data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 94), dtype=np.uint8)
    for i in range(n):
        X[i, rng.choice(94, 12, replace=False)] = 1
    return X, ((X[:, :7].argmax(1) + X[:, 7]) % 7).astype(np.int64)


@pytest.mark.parametrize("algo,params", [
    ("nb1", {"hidden": 5, "lr": 1e-3}),
    ("nb2", {"hidden": [1, 5], "lr": [1e-4, 1e-3]}),
    ("nb3", {"hidden": [1, 5], "lr": [1e-4, 1e-3]}),
])
def test_smoke_run_pp(algo, params, tmp_path):
    from run import run

    cfg = {"name": f"smoke_{algo}pp", "algorithm": algo,
           "params": {**params, "importance_weighting": "clipped", "net": FULL},
           "env": {"horizon": 2000, "drift_every": 1000, "data": None}, "log_every": 500}
    rec = run(cfg, seed=0, out_dir=tmp_path, data=_toy_data(), verbose=False)
    assert rec["summary"]["steps"] == 2000
    assert isinstance(make_bandit(algo, 94, 7, np.random.default_rng(0), **cfg["params"]).bank, PPBank)


def test_dense_adam_fast_path_matches_reference():
    """The in-place W1 path equals a straightforward Adam/AdamW implementation."""
    for opt in ("adam", "adamw"):
        rng = np.random.default_rng(13)
        bank = PPBank(D, K, [3, 2], [1e-2, 3e-2], rng, optimizer=opt, weight_decay=0.0 if opt == "adam" else 0.1)
        ref_m = np.zeros_like(bank.W1[0])
        ref_v = np.zeros_like(bank.W1[0])
        W = bank.W1[0].copy()
        lr_h = bank.lrs[bank.seg][:, None]
        xs = [sparse_x(rng) for _ in range(20)]
        for t, x in enumerate(xs, 1):
            # gradient on W1[0] from an SGD clone with lr=1
            clone = PPBank(D, K, [3, 2], [1.0, 1.0], np.random.default_rng(0))
            for n in ("W1", "W2", "b1", "b2"):
                getattr(clone, n)[:] = getattr(bank, n)
            before = clone.W1[0].copy()
            clone.update(x, 0, 1.0, 1.0)
            g = before - clone.W1[0]
            bank.update(x, 0, 1.0, 1.0)
            ref_m = 0.9 * ref_m + 0.1 * g
            ref_v = 0.999 * ref_v + 0.001 * g * g
            if opt == "adamw":
                W = W * (1 - lr_h * 0.1)
            W = W - lr_h * (ref_m / (1 - 0.9**t)) / (np.sqrt(ref_v / (1 - 0.999**t)) + 1e-8)
            np.testing.assert_allclose(bank.W1[0], W, rtol=1e-9, atol=1e-12)


def test_lazy_adam_touches_only_active_columns():
    rng = np.random.default_rng(14)
    bank = PPBank(D, K, [3], [1e-2], rng, optimizer="adamw", weight_decay=0.1, adam_mode="lazy")
    x1 = np.zeros(D, dtype=np.float32)
    x1[[0, 1]] = 1
    x2 = np.zeros(D, dtype=np.float32)
    x2[[2, 3]] = 1
    bank.update(x1, 0, 1.0, 1.0)
    W1 = bank.W1.copy()
    bank.update(x2, 0, 1.0, 1.0)
    d = bank.W1[0] - W1[0]
    assert np.all(d[:, [0, 1]] == 0) and np.all(d[:, [2, 3]] != 0) and np.all(d[:, 4:] == 0)


@pytest.mark.parametrize("algo,params", [
    ("nb1", {"hidden": 3, "lr": 0.1}),
    ("nb3", {"hidden": [1, 3], "lr": [1e-3, 1e-2], "importance_weighting": "clipped", "net": FULL}),
    ("lints", {}),
])
def test_bandit_state_pickles_and_resumes_identically(algo, params):
    import pickle

    rng = np.random.default_rng(0)
    b = make_bandit(algo, 94, 7, np.random.default_rng(1), **params)
    xs = [np.eye(94, dtype=np.float32)[rng.choice(94, 12, replace=False)].sum(0) for _ in range(30)]
    for x in xs[:15]:
        a, p = b.select(x)
        b.update(x, a, 1.0, p)
    c = pickle.loads(pickle.dumps(b))
    for x in xs[15:]:
        out = []
        for m in (b, c):
            a, p = m.select(x)
            m.update(x, a, float(a % 2), p)
            out.append((a, p))
        assert out[0][0] == out[1][0]
