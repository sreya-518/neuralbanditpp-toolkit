"""Correctness tests for the bandit kernels.

Strategy: (1) finite-difference gradient check of the network update; (2) exact step-by-step equivalence
between each numba kernel and a straightforward NumPy reference implementation written directly from the
paper's equations (numba's np.random reproduces NumPy's legacy Mersenne Twister stream for the same seed);
(3) short learning sanity checks.
"""

import math

import numpy as np
import pytest

from nbandit import StreamConfig, load_covtype, make_stream
from nbandit.algos import run_algorithm
from nbandit.algos.linear import run_banditron, run_linear_ucb_ts
from nbandit.algos.neural import (
    EXP3_ALL, EXP3_PLAYED, SEL_PER_ACTION, SEL_SINGLE,
    _backward, _exp3_probs, _forward, init_networks, run_committee,
)


@pytest.fixture(scope="module")
def data():
    return load_covtype()


@pytest.fixture(scope="module")
def stream(data):
    return make_stream(data, StreamConfig(T=400, seed=11))


sig = lambda z: 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------- gradient check
@pytest.mark.parametrize("use_bias", [False, True])
def test_backward_matches_numerical_gradient(use_bias):
    rng = np.random.default_rng(0)
    K, D, sizes = 3, 20, [4, 2]
    W1, B1, W2, B2, h_start = init_networks(K, D, sizes, rng, use_bias=use_bias)
    act = np.array([1, 5, 7, 12], dtype=np.int16)
    k, y, m = 2, 1.0, 0
    lr = np.array([1e-6, 1e-6])

    def loss(W1_, B1_, W2_, B2_):
        A = np.zeros((K, W1_.shape[2])); out = np.zeros((2, K))
        _forward(W1_, B1_, W2_, B2_, h_start, act, use_bias, A, out)
        return 0.5 * (out[m, k] - y) ** 2

    A = np.zeros((K, W1.shape[2])); out = np.zeros((2, K))
    _forward(W1, B1, W2, B2, h_start, act, use_bias, A, out)
    new = [a.copy() for a in (W1, B1, W2, B2)]
    _backward(*new, h_start, lr, lr, act, use_bias, A, out, k, y)
    analytic = [(old - n) / lr[0] for old, n in zip((W1, B1, W2, B2), new)]

    eps = 1e-6
    params = [W1, B1, W2, B2]
    checks = [(0, (k, 5, 1)), (0, (k, 12, 3)), (2, (k, 0)), (2, (k, 3))]
    if use_bias:
        checks += [(1, (k, 2)), (3, (k, 0))]
    for pi, idx in checks:
        plus = [p.copy() for p in params]; minus = [p.copy() for p in params]
        plus[pi][idx] += eps; minus[pi][idx] -= eps
        num = (loss(*plus) - loss(*minus)) / (2 * eps)
        assert analytic[pi][idx] == pytest.approx(num, rel=1e-4, abs=1e-10)
    # weights of other actions / inactive inputs / other models untouched
    # only action k's networks and only active inputs are touched (every model's k-network is updated,
    # as in Algorithm 2 "update of each network corresponding to the action k~ for each model")
    assert np.all(analytic[0][:k] == 0) and np.all(analytic[0][k, 0] == 0)
    assert np.any(analytic[0][k, :, 4:] != 0)


def test_exp3_probs():
    p = np.zeros(4)
    _exp3_probs(np.array([0.0, 50.0, -3.0, 1.0]), 0.1, p)
    assert p.sum() == pytest.approx(1.0)
    assert p.min() >= 0.1 / 4 - 1e-12


# ---------------------------------------------------------------- NumPy references
def ref_committee(data, stream, models, gamma, gamma_model, selector, exp3_mode, seed, init_seed):
    rng = np.random.default_rng(init_seed)
    K, D = data.k, data.d
    W1, _, W2, _, h_start = init_networks(K, D, [c for c, _ in models], rng)
    lrs = [l for _, l in models]
    M = len(models)
    nets = [(W1[:, :, h_start[m]:h_start[m + 1]].copy(), W2[:, h_start[m]:h_start[m + 1]].copy()) for m in range(M)]
    n_e = 1 if selector == SEL_SINGLE else K
    w = np.ones((n_e, M))
    np.random.seed(seed)
    draw = lambda p: min(int(np.searchsorted(np.cumsum(p), np.random.random(), side="right")), len(p) - 1)
    rewards = []
    for t in range(stream.T):
        x = data.X[stream.rows[t]].astype(float)
        label = stream.labels[t]
        hid = [sig(np.einsum("d,kdh->kh", x, V)) for V, _ in nets]
        out = np.array([sig((hid[m] * nets[m][1]).sum(1)) for m in range(M)])  # (M, K)
        pm = (1 - gamma_model) * w / w.sum(1, keepdims=True) + gamma_model / M
        if selector == SEL_SINGLE:
            mt = draw(pm[0]) if M > 1 else 0
            k_hat = int(np.argmax(out[mt]))
        else:
            drawn = [draw(pm[k]) for k in range(K)]
            k_hat = int(np.argmax([out[drawn[k], k] for k in range(K)]))
        P = np.full(K, gamma / K); P[k_hat] += 1 - gamma
        kp = draw(P)
        y = float(kp == label)
        rewards.append(int(y))
        for m, (V, U) in enumerate(nets):  # plain SGD on the played arm's network of every model
            o, a = out[m, kp], hid[m][kp]
            d_o = (o - y) * o * (1 - o)
            d_h = d_o * U[kp] * a * (1 - a)
            U[kp] -= lrs[m] * d_o * a
            V[kp] -= lrs[m] * np.outer(x, d_h)
        upd = lambda e, mm: np.exp(gamma_model * y / (pm[e, mm] * M))
        if selector == SEL_SINGLE:
            if M > 1:
                w[0, mt] *= upd(0, mt)
        elif exp3_mode == EXP3_PLAYED:
            w[kp, drawn[kp]] *= upd(kp, drawn[kp])
        else:
            for k in range(K):
                w[k, drawn[k]] *= upd(k, drawn[k])
    return np.array(rewards, dtype=np.int8)


@pytest.mark.parametrize("selector,exp3_mode,M", [
    (SEL_SINGLE, EXP3_PLAYED, 1),      # NB1
    (SEL_SINGLE, EXP3_PLAYED, 3),      # NB2
    (SEL_PER_ACTION, EXP3_PLAYED, 3),  # NB3
    (SEL_PER_ACTION, EXP3_ALL, 3),     # NB3, update all EXP3s
])
def test_committee_matches_reference(data, stream, selector, exp3_mode, M):
    models = [(3, 0.5), (1, 1.0), (5, 0.1)][:M]
    gamma, gm = 0.2, 0.3  # large exploration so that rare branches are exercised
    rng = np.random.default_rng(5)
    W1, B1, W2, B2, h_start = init_networks(data.k, data.d, [c for c, _ in models], rng)
    lrs = np.array([l for _, l in models])
    r = run_committee(data.active, stream.rows, stream.labels, W1, B1, W2, B2, h_start, lrs,
                      gamma, gm, selector, exp3_mode, False, 123, 100,
                      np.zeros(0, dtype=np.int64), 0, -1.0, 1.0, False, 0, 0.5, 0.0,
                      False, 0.05, 50.0, 0, 1, False, 1.0, 0, 1, 0.0, 0.0)[0]
    ref = ref_committee(data, stream, models, gamma, gm, selector, exp3_mode, 123, 5)
    assert np.array_equal(r, ref)


def ref_banditron(data, stream, gamma, seed):
    K, D = data.k, data.d
    W = np.zeros((K, D)); np.random.seed(seed); out = []
    for t in range(stream.T):
        act = data.active[stream.rows[t]]; x = data.X[stream.rows[t]].astype(float); label = stream.labels[t]
        s = np.array([sum(W[k, j] for j in act) for k in range(K)])  # same summation order as kernel
        best = np.flatnonzero(s == s.max())
        # same reservoir tie-breaking as the kernel
        k_hat, n = best[0], 1
        for i in best[1:]:
            n += 1
            if np.random.random() < 1.0 / n:
                k_hat = i
        P = np.full(K, gamma / K); P[k_hat] += 1 - gamma
        kp = min(int(np.searchsorted(np.cumsum(P), np.random.random(), side="right")), K - 1)
        U = np.zeros((K, D)); U[k_hat] -= x
        if kp == label:
            U[kp] += x / P[kp]
        W += U; out.append(int(kp == label))
    return np.array(out, dtype=np.int8)


def test_banditron_matches_reference(data, stream):
    r, _ = run_banditron(data.active, stream.rows, stream.labels, data.k, data.d, 0.1, 9)
    assert np.array_equal(r, ref_banditron(data, stream, 0.1, 9))


@pytest.mark.parametrize("ts", [False, True])
def test_linucb_cts_match_explicit_inverse(data, stream, ts):
    """Reference recomputes A^-1 by explicit inversion (no Sherman-Morrison)."""
    K, D, alpha = data.k, data.d, 0.7
    T = 150
    r, _ = run_linear_ucb_ts(data.active, stream.rows[:T], stream.labels[:T], K, D, alpha, ts, 4)
    A = np.stack([np.eye(D)] * K); b = np.zeros((K, D)); np.random.seed(4); ref = []
    for t in range(T):
        x = data.X[stream.rows[t]].astype(float); label = stream.labels[t]
        s = np.zeros(K); mean = np.zeros(K)
        for k in range(K):
            Ainv = np.linalg.inv(A[k]); mean[k] = b[k] @ Ainv @ x
            sd = math.sqrt(x @ Ainv @ x)
            s[k] = mean[k] + alpha * sd * (np.random.standard_normal() if ts else 1.0)
        def amax(v):
            best = np.flatnonzero(np.isclose(v, v.max(), rtol=0, atol=1e-9)); i, n = best[0], 1
            for j in best[1:]:
                n += 1
                if np.random.random() < 1.0 / n:
                    i = j
            return i
        kp = amax(s)
        A[kp] += np.outer(x, x); b[kp] += x * (kp == label); ref.append(int(kp == label))
    assert np.array_equal(r, np.array(ref, dtype=np.int8))


# ---------------------------------------------------------------- learning sanity
@pytest.mark.parametrize("algo,params", [
    ("nb1", {"hidden": 25, "lr": 0.1, "gamma": 0.005}),
    ("nb2", {"models": [(5, 0.1), (25, 1.0)], "gamma": 0.005}),
    ("nb3", {"models": [(5, 0.1), (25, 1.0)], "gamma": 0.005}),
    ("banditron", {"gamma": 0.05}),
    ("linucb", {"alpha": 0.5}),
    ("cts", {"v": 0.25}),
])
def test_algorithms_learn(data, algo, params):
    s = make_stream(data, StreamConfig(T=80_000, seed=0))
    res = run_algorithm(algo, data, s, seed=0, **params)
    acc = res["rewards"][-20_000:].mean()
    assert acc > 0.53, f"{algo} accuracy {acc:.3f} not above the 48.8% majority-class rate"


# ---------------------------------------------------------------- re-learning mode
def test_relearn_mode_effects(data):
    """Oracle re-learning: the mode changes behavior only from the trigger on, and each knob does something."""
    s = make_stream(data, StreamConfig(T=40_000, seed=0, drift_every=20_000))
    base = run_algorithm("nb2", data, s, seed=0, models=[(5, 0.1), (25, 1.0)])
    for kw in [dict(reset_exp3=True), dict(gamma_boost=0.2), dict(lr_mult=3.0), dict(reinit="output"),
               dict(reinit="all")]:
        res = run_algorithm("nb2", data, s, seed=0, models=[(5, 0.1), (25, 1.0)], relearn_at="oracle",
                            relearn_len=5_000, **kw)
        assert np.array_equal(res["rewards"][:20_000], base["rewards"][:20_000]), kw
        assert not np.array_equal(res["rewards"][20_000:], base["rewards"][20_000:]), kw
    res = run_algorithm("nb2", data, s, seed=0, models=[(5, 0.1), (25, 1.0)], relearn_at="oracle",
                        reset_exp3=True)
    assert np.allclose(res["exp3_probs"][20_000 // 5000, 0], 0.5)  # uniform right after the reset


def test_diagnostic_logs(data):
    s = make_stream(data, StreamConfig(T=20_000, seed=0))
    res = run_algorithm("nb2", data, s, seed=0, models=[(5, 0.1), (25, 1.0)])
    assert res["model_acc"].shape == (4, 2) and np.all((res["model_acc"] >= 0) & (res["model_acc"] <= 1))
    assert res["saturation"].shape == (4, 2) and res["w2_mean_abs"].min() > 0


def test_detector_only_observes(data):
    """Detector on but no re-learning action: rewards identical to the original algorithm (detector uses no RNG)."""
    s = make_stream(data, StreamConfig(T=60_000, seed=1, drift_every=30_000))
    for variant in ("nb2", "nb3"):
        base = run_algorithm(variant, data, s, seed=0, models=[(5, 0.1), (25, 1.0)])
        det = run_algorithm(variant, data, s, seed=0, models=[(5, 0.1), (25, 1.0)], relearn_at="detector",
                            det_warmup=10_000, det_cooldown=10_000)
        assert np.array_equal(base["rewards"], det["rewards"])
        # the drift at 30k is detected, promptly
        assert np.any((det["alarms"] >= 30_000) & (det["alarms"] < 32_000)), det["alarms"]


def test_detector_triggers_relearning(data):
    s = make_stream(data, StreamConfig(T=60_000, seed=1, drift_every=30_000))
    res = run_algorithm("nb2", data, s, seed=0, models=[(5, 0.1), (25, 1.0)], relearn_at="detector",
                        det_warmup=10_000, det_cooldown=10_000, reinit="output", reset_exp3=True)
    assert len(res["alarms"]) >= 1 and np.array_equal(res["relearn_triggers"], res["alarms"] + 1)
    first = int(res["alarms"][0]) + 1  # re-learning starts the step after the first alarm
    base = run_algorithm("nb2", data, s, seed=0, models=[(5, 0.1), (25, 1.0)])
    assert np.array_equal(res["rewards"][:first], base["rewards"][:first])
    assert not np.array_equal(res["rewards"][first:], base["rewards"][first:])


def test_soft_reset_zero_equals_hard_reset(data):
    s = make_stream(data, StreamConfig(T=30_000, seed=0, drift_every=15_000))
    kw = dict(models=[(5, 0.1), (25, 1.0)], relearn_at="oracle", reinit="output")
    a = run_algorithm("nb2", data, s, seed=0, **kw)
    b = run_algorithm("nb2", data, s, seed=0, reinit_shrink=0.0, **kw)
    c = run_algorithm("nb2", data, s, seed=0, reinit_shrink=0.5, **kw)
    assert np.array_equal(a["rewards"], b["rewards"]) and not np.array_equal(a["rewards"], c["rewards"])


def test_offline_detector_matches_kernel(data):
    from nbandit.detectors import page_hinkley
    s = make_stream(data, StreamConfig(T=60_000, seed=1, drift_every=30_000))
    res = run_algorithm("nb2", data, s, seed=0, models=[(5, 0.1), (25, 1.0)], relearn_at="detector",
                        det_warmup=10_000, det_cooldown=10_000, log_residual=True)
    off = page_hinkley(res["residual"], 0.05, 50.0, 10_000, 10_000)
    assert np.array_equal(off, res["alarms"])


def test_dual_detector_matches_kernel(data):
    """The slow (gradual-drift) Page-Hinkley test: offline copy equals the kernel, and lambda_s = 0 is a no-op."""
    from nbandit.detectors import page_hinkley_dual
    s = make_stream(data, StreamConfig(T=80_000, seed=1, drift_every=30_000, transition=20_000))
    kw = dict(models=[(5, 0.1), (25, 1.0)], relearn_at="detector", det_warmup=10_000, det_cooldown=10_000,
              ph_delta=0.2, ph_lambda=10.0, log_residual=True)
    one = run_algorithm("nb2", data, s, seed=0, **kw)
    off_one, src_one = page_hinkley_dual(one["residual"], 0.2, 10.0, 0.01, 0.0 + 1e300, 10_000, 10_000)
    assert np.array_equal(off_one, one["alarms"]) and (src_one == 0).all()
    two = run_algorithm("nb2", data, s, seed=0, ph_delta_s=0.01, ph_lambda_s=20.0, **kw)
    off, src = page_hinkley_dual(two["residual"], 0.2, 10.0, 0.01, 20.0, 10_000, 10_000)
    assert np.array_equal(off, two["alarms"]) and np.array_equal(src, two["alarm_source"])
    assert (src == 1).any()  # the slow test fires on this gradual stream



@pytest.mark.parametrize("kw", [dict(out_lr_mult=5.0), dict(replay_k=2, replay_size=1000)])
def test_warm_restart_and_replay_act_only_after_trigger(data, kw):
    s = make_stream(data, StreamConfig(T=40_000, seed=0, drift_every=20_000))
    base = dict(models=[(5, 0.1), (25, 1.0)], relearn_at="oracle", reinit="output", relearn_len=5_000)
    a = run_algorithm("nb2", data, s, seed=0, **base)
    b = run_algorithm("nb2", data, s, seed=0, **base, **kw)
    assert np.array_equal(a["rewards"][:20_000], b["rewards"][:20_000])
    assert not np.array_equal(a["rewards"][20_000:], b["rewards"][20_000:])
    assert b["weights_finite"]


def test_separate_output_lr_matches_reference_gradient():
    """With lr_out != lr, only the output-layer step size changes."""
    rng = np.random.default_rng(1)
    K, D, sizes = 2, 10, [3]
    W1, B1, W2, B2, h_start = init_networks(K, D, sizes, rng)
    act = np.array([0, 4], dtype=np.int16)
    A = np.zeros((K, 3)); out = np.zeros((1, K))
    _forward(W1, B1, W2, B2, h_start, act, False, A, out)
    a1 = [x.copy() for x in (W1, B1, W2, B2)]; a2 = [x.copy() for x in (W1, B1, W2, B2)]
    _backward(*a1, h_start, np.array([0.1]), np.array([0.1]), act, False, A, out, 1, 1.0)
    _backward(*a2, h_start, np.array([0.1]), np.array([0.3]), act, False, A, out, 1, 1.0)
    assert np.allclose(a1[0], a2[0])  # hidden layer identical
    assert np.allclose(W2 - a2[2], 3 * (W2 - a1[2]))  # output step 3x larger
