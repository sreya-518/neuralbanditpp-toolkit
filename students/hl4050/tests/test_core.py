"""Unit tests: compiled kernels against the NumPy reference, plus invariants of the algorithms."""
import math

import numpy as np
import pytest

from ncb import committee as C
from ncb import linear as LN
from ncb import reference as R
from ncb.data import BanditDataset, dense_to_csr
from ncb.runner import RunSpec, paper_committee, run_one


def tiny_dataset(n=400, d=9, k=4, seed=0, binary=False):
    rng = np.random.default_rng(seed)
    if binary:
        X = (rng.random((n, d)) < 0.4).astype(float)
        X[:, 0] = 1.0
    else:
        X = rng.normal(size=(n, d))
        X[:, 0] = 1.0
    w = rng.normal(size=(k, d))
    y = np.argmax(X @ w.T + 0.1 * rng.normal(size=(n, k)), axis=1)
    indptr, indices, values = dense_to_csr(X)
    return BanditDataset("tiny", indptr, indices, values, y.astype(np.int64), d, k), X


def test_csr_roundtrip():
    ds, X = tiny_dataset()
    assert np.allclose(ds.dense(), X)


def test_forward_matches_reference():
    ds, X = tiny_dataset()
    hidden = np.array([3, 5, 2], dtype=np.int64)
    W1, W2 = C.init_weights(ds.n_arms, ds.n_features, hidden, 11, 0.5)
    assert W1.min() > -0.5 and W1.max() < 0.5
    offsets = np.concatenate([[0], np.cumsum(hidden)]).astype(np.int64)
    H = int(offsets[-1])
    act, hid, out = np.empty(H), np.empty((ds.n_arms, H)), np.empty((3, ds.n_arms))
    i = 17
    C.forward_all(W1, W2, offsets, ds.indices, ds.values, ds.indptr[i], ds.indptr[i + 1], act, hid, out)
    for m in range(3):
        sl = slice(offsets[m], offsets[m + 1])
        for k in range(ds.n_arms):
            _, o = R.mlp_forward(W1[k][:, sl], W2[k, sl], X[i])
            assert out[m, k] == pytest.approx(o, rel=1e-12)


@pytest.mark.parametrize("loss_id,loss_name", [(C.LOSS_SQUARED, "squared"), (C.LOSS_LOG, "log")])
def test_backward_is_a_gradient_step(loss_id, loss_name):
    """The compiled update equals ``-step * gradient``; the gradient is checked by finite differences."""
    ds, X = tiny_dataset()
    hidden = np.array([4, 3], dtype=np.int64)
    W1, W2 = C.init_weights(ds.n_arms, ds.n_features, hidden, 5, 0.5)
    offsets = np.concatenate([[0], np.cumsum(hidden)]).astype(np.int64)
    H = int(offsets[-1])
    act, hid, out, delta = np.empty(H), np.empty((ds.n_arms, H)), np.empty((2, ds.n_arms)), np.empty(H)
    i, arm, target = 3, 2, 1.0
    steps = np.array([0.3, 0.05])
    W1_before, W2_before = W1.copy(), W2.copy()
    C.forward_all(W1, W2, offsets, ds.indices, ds.values, ds.indptr[i], ds.indptr[i + 1], act, hid, out)
    C.backward_arm(W1, W2, offsets, ds.indices, ds.values, ds.indptr[i], ds.indptr[i + 1], hid, out, arm,
                   target, steps, np.array([loss_id, loss_id], dtype=np.int64), delta)
    # other arms untouched
    for k in range(ds.n_arms):
        if k != arm:
            assert np.array_equal(W1[k], W1_before[k]) and np.array_equal(W2[k], W2_before[k])
    for m in range(2):
        sl = slice(offsets[m], offsets[m + 1])
        w1 = W1_before[arm][:, sl].copy()
        w2 = W2_before[arm, sl].copy()
        g1, g2 = R.mlp_gradients(w1, w2, X[i], target, loss_name)
        n1, n2 = R.numerical_gradients(w1, w2, X[i], target, loss_name)
        assert np.allclose(g1, n1, atol=1e-7) and np.allclose(g2, n2, atol=1e-7)
        assert np.allclose(W1[arm][:, sl], w1 - steps[m] * g1, atol=1e-12)
        assert np.allclose(W2[arm, sl], w2 - steps[m] * g2, atol=1e-12)


def test_igw_matches_reference_and_is_a_distribution():
    rng = np.random.default_rng(0)
    for _ in range(200):
        K = int(rng.integers(2, 12))
        scores = rng.random(K)
        gamma = float(10 ** rng.uniform(-1, 4))
        p = np.empty(K)
        best = C.igw_distribution(scores, gamma, p, K)
        ref = R.inverse_gap_weighting(scores, gamma)
        assert best == int(np.argmax(scores))
        assert np.allclose(p, ref)
        assert p.min() > 0 and p.sum() == pytest.approx(1.0)
        assert p[best] >= 1.0 / K - 1e-12


def test_igw_per_round_inequality():
    """Per-round inequality behind SquareCB (Foster & Rakhlin, 2020, Lemma 3).

    For any predictions ``yhat`` and true means ``f`` in [0, 1]^K, and p = IGW(yhat, gamma):
        sum_a p_a (max f - f_a)  <=  2K / gamma + (gamma / 4) sum_a p_a (yhat_a - f_a)^2 .
    Checked on random and on adversarially structured instances.
    """
    rng = np.random.default_rng(1)
    worst = -np.inf
    for trial in range(20000):
        K = int(rng.integers(2, 9))
        gamma = float(10 ** rng.uniform(0, 3.5))
        yhat = rng.random(K)
        if trial % 3 == 0:  # true means equal to the predictions except one arm pushed up
            f = yhat.copy()
            f[rng.integers(K)] = 1.0
        elif trial % 3 == 1:
            f = np.clip(yhat + rng.normal(scale=1.0 / math.sqrt(gamma), size=K), 0, 1)
        else:
            f = rng.random(K)
        p = R.inverse_gap_weighting(yhat, gamma)
        lhs = float(p @ (f.max() - f))
        rhs = 2 * K / gamma + gamma / 4 * float(p @ (yhat - f) ** 2)
        worst = max(worst, lhs - rhs)
    assert worst <= 1e-12


def test_exp3_and_fixed_share_reference_formulas():
    w = np.array([1.0, 2.0, 1.0])
    p = R.exp3_probabilities(w, 0.1)
    assert p.sum() == pytest.approx(1.0) and p[1] == pytest.approx(0.9 * 0.5 + 0.1 / 3)
    w2 = R.exp3_update(w, p, 1, 1.0, 0.1)
    assert w2[0] == 1.0 and w2[1] == pytest.approx(2.0 * math.exp(0.1 / (p[1] * 3)))
    v = R.fixed_share_update(np.full(4, 0.25), [0.1, 0.9, 0.5, 0.5], 0.0, eta=0.5, alpha=0.1)
    assert v.sum() == pytest.approx(1.0) and v.min() >= 0.1 / 4 and np.argmax(v) == 0


def _spec(label, **params):
    return RunSpec(label=label, kind="committee", params=params, horizon=3000, log_every=500, seed=3)


def test_runs_are_deterministic_and_seed_dependent():
    ds, _ = tiny_dataset(binary=True)
    a = run_one(ds, _spec("a", hidden=[4, 8], lrs=[0.5, 0.1], select="exp3", ipw="none"))
    b = run_one(ds, _spec("a", hidden=[4, 8], lrs=[0.5, 0.1], select="exp3", ipw="none"))
    assert np.array_equal(a["cum_reward"], b["cum_reward"])
    s2 = _spec("a", hidden=[4, 8], lrs=[0.5, 0.1], select="exp3", ipw="none")
    s2.seed = 4
    c = run_one(ds, s2)
    assert not np.array_equal(a["cum_reward"], c["cum_reward"])


@pytest.mark.parametrize("select", ["exp3", "exp3_per_arm", "ewa", "ewa_per_arm", "uniform_avg", "random_member", "exp4"])
def test_every_selection_mode_learns(select):
    ds, _ = tiny_dataset(n=2000, binary=True)
    spec = RunSpec(label=select, kind="committee",
                   params=dict(hidden=[8, 16], lrs=[0.5, 0.5], select=select, ipw="none", gamma=0.02, eta=0.5),
                   horizon=40000, log_every=5000, seed=0)
    r = run_one(ds, spec)
    acc_last = (r["cum_reward"][-1] - r["cum_reward"][-3]) / 10000
    assert acc_last > 1.0 / ds.n_arms + 0.2
    assert np.all(np.diff(r["cum_reward"]) >= 0)
    assert np.allclose(r["weight_log"].sum(axis=-1), 1.0)


def test_ewa_regret_bound_holds_on_a_real_run():
    """With eta = 1/2 and no fixed share, the committee's cumulative squared loss on the played arms
    exceeds that of its best member by at most 2 ln M (exp-concavity of the squared loss on [0, 1])."""
    ds, _ = tiny_dataset(n=2000, binary=True)
    hidden, lrs = [2, 4, 8, 16, 4, 8], [0.5, 0.5, 0.5, 0.5, 0.05, 0.05]
    spec = RunSpec(label="ewa", kind="committee",
                   params=dict(hidden=hidden, lrs=lrs, select="ewa", explore="igw", gamma=100.0, ipw="none",
                               eta=0.5, alpha=0.0),
                   horizon=30000, log_every=1000, seed=1)
    r = run_one(ds, spec)
    gap = r["agg_sq_loss"] - r["member_sq_loss"].min(axis=1)
    assert gap.max() <= 2 * math.log(len(hidden)) + 1e-9


def test_fixed_share_keeps_a_weight_floor():
    ds, _ = tiny_dataset(n=2000, binary=True)
    spec = RunSpec(label="fs", kind="committee",
                   params=dict(hidden=[2, 16], lrs=[0.01, 0.5], select="ewa", ipw="none", alpha=1e-3),
                   horizon=20000, log_every=1000, seed=1)
    r = run_one(ds, spec)
    assert r["weight_log"].min() >= 1e-3 / 2 - 1e-12


def test_literal_importance_weight_scales_the_step():
    """With gamma = 0.5 and K = 4 an exploratory play has P = 0.125, i.e. an 8x step; capping at 1 must
    reproduce the unweighted run exactly."""
    ds, _ = tiny_dataset(binary=True)
    base = dict(hidden=[6], lrs=[0.2], select="exp3", gamma=0.5)
    a = run_one(ds, _spec("lit", **base, ipw="literal"))
    b = run_one(ds, _spec("cap", **base, ipw="literal", ipw_cap=1.0))
    c = run_one(ds, _spec("none", **base, ipw="none"))
    assert np.array_equal(b["cum_reward"], c["cum_reward"])
    assert not np.array_equal(a["cum_reward"], c["cum_reward"])


def test_drift_rotates_labels():
    """A committee that has converged loses accuracy right after a rotation of the labels."""
    ds, _ = tiny_dataset(n=2000, binary=True)
    spec = RunSpec(label="d", kind="committee", params=dict(hidden=[16], lrs=[0.5], select="exp3", ipw="none"),
                   horizon=60000, drift_period=30000, log_every=2000, seed=0)
    r = run_one(ds, spec)
    per = np.diff(np.concatenate([[0.0], r["cum_reward"]])) / 2000
    assert per[15] < per[14] - 0.1


def test_linucb_matches_dense_reference():
    ds, X = tiny_dataset(n=300, d=6, k=3)
    T = 200
    out = LN.run_linear(ds.indptr, ds.indices, ds.values, ds.labels, ds.n_arms, ds.n_features, T, 0, 0, 0,
                        1.0, 0.0, 1.0, 0, LN.LIN_UCB, 0.7, 1.0, 1)
    ref = R.DenseLinUCB(ds.n_arms, ds.n_features, alpha=0.7)
    rewards = []
    for t in range(T):
        arm = int(np.argmax(ref.scores(X[t])))
        r = float(arm == ds.labels[t])
        ref.update(arm, X[t], r)
        rewards.append(r)
    assert np.allclose(out[0], np.cumsum(rewards))


def test_banditron_runs_and_learns_a_linear_problem():
    ds, _ = tiny_dataset(n=3000, d=8, k=3)
    out = LN.run_banditron(ds.indptr, ds.indices, ds.values, ds.labels, ds.n_arms, ds.n_features, 30000, 0, 0, 0,
                           1.0, 0.0, 1.0, 0, 0.05, 1000)
    acc_last = (out[0][-1] - out[0][-11]) / 10000
    assert acc_last > 0.6


def test_paper_committee_has_15_models():
    hidden, lrs = paper_committee()
    assert len(hidden) == 15 and sorted(set(hidden)) == [1, 5, 25, 50, 100] and sorted(set(lrs)) == [0.01, 0.1, 1.0]


def test_silent_drift_environment():
    """In the silent environment the incumbent arm keeps its reward and a better arm appears."""
    from ncb.env import ENV_ROTATION, ENV_SILENT, arm_means

    m = np.empty(5)
    assert arm_means(2, 10, 100, 5, ENV_ROTATION, 1.0, 0.0, 1.0, m) == 2 and m[2] == 1.0 and m.sum() == 1.0
    assert arm_means(2, 250, 100, 5, ENV_ROTATION, 1.0, 0.0, 1.0, m) == 4 and m[4] == 1.0 and m.sum() == 1.0
    assert arm_means(2, 10, 100, 5, ENV_SILENT, 0.6, 0.1, 0.9, m) == 2 and m[2] == 0.6
    best = arm_means(2, 150, 100, 5, ENV_SILENT, 0.6, 0.1, 0.9, m)
    assert best == 3 and m[3] == 0.9 and m[2] == 0.6 and m[0] == 0.1


def test_igw_schedule_explores_less_over_time():
    ds, _ = tiny_dataset(n=2000, binary=True)
    base = dict(hidden=[8], lrs=[0.5], select="ewa", ipw="none", explore="igw")
    const = run_one(ds, RunSpec("c", "committee", dict(base, gamma=5.0), horizon=20000, log_every=5000, seed=0))
    sched = run_one(ds, RunSpec("s", "committee", dict(base, gamma=5.0, gamma_power=0.5), horizon=20000,
                                log_every=5000, seed=0))
    assert sched["cum_explore"][-1] < const["cum_explore"][-1]


def test_neural_ucb_with_zero_width_equals_greedy_member():
    """Cross-check of two kernels: NeuralUCB with nu = 0 is a greedy single network, which must give
    exactly the same trajectory as a one-member committee that never explores."""
    ds, _ = tiny_dataset(n=1500, binary=True)
    a = run_one(ds, RunSpec("ucb0", "neural_ucb", dict(hidden=12, lr=0.5, nu=0.0), horizon=20000, log_every=1000, seed=2))
    b = run_one(ds, RunSpec("greedy", "committee", dict(hidden=[12], lrs=[0.5], select="exp3", gamma=0.0, ipw="none"),
                            horizon=20000, log_every=1000, seed=2))
    assert np.array_equal(a["cum_reward"], b["cum_reward"])


@pytest.mark.parametrize("mode", ["ucb", "ts"])
def test_neural_ucb_and_ts_learn(mode):
    ds, _ = tiny_dataset(n=2000, binary=True)
    r = run_one(ds, RunSpec(mode, "neural_ucb", dict(hidden=16, lr=0.5, nu=0.05, mode=mode), horizon=40000,
                            log_every=5000, seed=0))
    assert (r["cum_reward"][-1] - r["cum_reward"][-3]) / 10000 > 1.0 / ds.n_arms + 0.2
    assert r["cum_explore"][-1] > 0


def test_bootstrapped_ensemble_runs_and_learns():
    ds, _ = tiny_dataset(n=2000, binary=True)
    r = run_one(ds, RunSpec("boot", "committee",
                            dict(hidden=[16] * 5, lrs=[0.5] * 5, select="random_member", gamma=0.0, ipw="none",
                                 bootstrap=True), horizon=40000, log_every=5000, seed=0))
    assert (r["cum_reward"][-1] - r["cum_reward"][-3]) / 10000 > 1.0 / ds.n_arms + 0.2
    assert np.allclose(r["sel_counts"].sum(axis=1), 5000)


def test_member_reset_reinitialises_weights():
    """A member that is re-initialised every 5000 rounds performs worse right after each reset."""
    ds, _ = tiny_dataset(n=2000, binary=True)
    r = run_one(ds, RunSpec("reset", "committee", dict(hidden=[16], lrs=[0.5], select="exp3", ipw="none",
                                                        reset_period=20000), horizon=40000, log_every=2000, seed=0))
    per = np.diff(np.concatenate([[0.0], r["cum_reward"]])) / 2000
    assert per[10] < per[9] - 0.05


def test_replay_is_off_by_default_and_speeds_up_learning_when_on():
    ds, _ = tiny_dataset(n=3000, binary=True)
    base = dict(hidden=[16], lrs=[0.2], select="exp3", gamma=0.0, ipw="none", loss=1)
    off = run_one(ds, RunSpec("off", "committee", dict(base), horizon=6000, log_every=1000, seed=1))
    off2 = run_one(ds, RunSpec("off", "committee", dict(base, replay_window=50), horizon=6000, log_every=1000, seed=1))
    on = run_one(ds, RunSpec("on", "committee", dict(base, replay_steps=4, replay_window=3000), horizon=6000,
                             log_every=1000, seed=1))
    assert np.array_equal(off["cum_reward"], off2["cum_reward"])  # the window is irrelevant without replay steps
    assert on["cum_reward"][-1] > off["cum_reward"][-1]


def test_replay_window_limits_memory():
    """After a drift, a member replaying a long window keeps re-learning obsolete rewards and recovers
    more slowly than a member with a short window."""
    ds, _ = tiny_dataset(n=3000, binary=True)
    base = dict(hidden=[16], lrs=[0.2], select="exp3", gamma=0.0, ipw="none", loss=1, replay_steps=4)
    kw = dict(horizon=40000, drift_period=20000, log_every=1000, seed=1)
    short = run_one(ds, RunSpec("short", "committee", dict(base, replay_window=500), **kw))
    long_ = run_one(ds, RunSpec("long", "committee", dict(base, replay_window=20000), **kw))
    after = lambda r: r["cum_reward"][24] - r["cum_reward"][19]  # 5000 rounds after the drift
    assert after(short) > after(long_)
