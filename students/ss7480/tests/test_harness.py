import numpy as np

from nbpp.algorithms import UniformRandom
from nbpp.evaluation import metrics, streams
from nbpp.evaluation.runner import run


def labels(regime, n=3000, seed=0, **kw):
    X, y = streams.make_synthetic(n=500)
    return np.array([r.label for r in streams.Stream(X, y, regime=regime, seed=seed, **kw).rounds(n)])


def test_bins94_shape():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(size=(1000, 10)), rng.integers(0, 2, size=(1000, 44))], axis=1)
    B = streams.encode_bins94(X)
    assert B.shape == (1000, 94)
    # each continuous column lights exactly one of its 5 bins
    assert np.all(B[:, :50].reshape(1000, 10, 5).sum(axis=2) == 1)


def test_stream_is_reproducible():
    assert np.array_equal(labels("r2", period=1000, ramp=400), labels("r2", period=1000, ramp=400))
    assert not np.array_equal(labels("r0", seed=0), labels("r0", seed=1))


def test_r0_shifts_every_class():
    X, y = streams.make_synthetic(n=500)
    s = streams.Stream(X, y, regime="r0", period=500)
    got = np.array([r.label for r in s.rounds(1000)])
    base = y[s.order]
    assert np.array_equal(got[:500], base)
    assert np.array_equal(got[500:], (base + 1) % 7)


def test_r3_moves_two_classes_only():
    X, y = streams.make_synthetic(n=500)
    s = streams.Stream(X, y, regime="r3", period=500)
    assert np.sum(s._perm(1) != s._perm(0)) == 2


def test_r2_ramps():
    X, y = streams.make_synthetic(n=500)
    s = streams.Stream(X, y, regime="r2", period=500, ramp=400)
    got = np.array([r.label for r in s.rounds(1000)])
    new = (y[s.order] + 1) % 7
    early, late = np.mean(got[500:600] == new[:100]), np.mean(got[800:900] == new[300:400])
    assert early < late
    assert np.array_equal(got[900:], new[400:])


def test_uniform_run_and_metrics():
    X, y = streams.make_synthetic(n=2000)
    s = streams.Stream(X, y, regime="r1", period=5000)
    out = run(UniformRandom(s.n_features, s.n_actions), s, 20_000)
    assert abs(out["correct"].mean() - 1 / 7) < 0.02
    assert out["drift_times"] == [5000, 10000, 15000]
    # r1 flips about 10% of rewards
    assert abs(np.mean(out["correct"] != out["reward"]) - 0.1) < 0.02
    area = metrics.post_drift_regret_area(out["correct"], out["drift_times"], horizon=2000, window=1000)
    assert abs(area - 2000 * 6 / 7) < 100


def test_adaptation_time():
    # perfect, then wrong for 300 rounds after the drift at 1000, then perfect again
    c = np.ones(3000, dtype=np.int8)
    c[1000:1300] = 0
    t = metrics.adaptation_time(c, 1000, window=100, plateau=500, tol=0.02)
    assert 380 <= t <= 400
    assert metrics.window_accuracy(c, 100)[999] == 1.0


def test_policies_learn_synthetic():
    from nbpp.algorithms import LinUCB, NeuralBandit1, NeuralBandit2, NeuralBandit3

    X, y = streams.make_synthetic(n=3000, n_features=10, n_actions=4)
    for make in (lambda s: LinUCB(s.n_features, s.n_actions, alpha=0.5),
                 lambda s: NeuralBandit1(s.n_features, s.n_actions, hidden=25, lr=1.0, gamma=0.05),
                 lambda s: NeuralBandit2(s.n_features, s.n_actions, hidden=(5, 25), lrs=(0.1, 1.0), gamma=0.05),
                 lambda s: NeuralBandit3(s.n_features, s.n_actions, hidden=(5, 25), lrs=(0.1, 1.0), gamma=0.05)):
        s = streams.Stream(X, y, regime="r0", period=10**9)
        out = run(make(s), s, 15_000)
        # chance is 0.25
        assert out["correct"][-3000:].mean() > 0.5


def test_reset_fires_after_a_drift_not_before():
    from nbpp.algorithms import NeuralBandit3

    X, y = streams.make_synthetic(n=3000, n_features=10, n_actions=4)
    s = streams.Stream(X, y, regime="r0", period=12_000)
    pol = NeuralBandit3(s.n_features, s.n_actions, hidden=(5, 25), lrs=(0.1, 1.0), gamma=0.05, reset=True)
    run(pol, s, 16_000)
    assert pol.alarms and min(pol.alarms) > 12_000 and min(pol.alarms) < 14_000


def test_reset_halves_can_be_switched_off():
    from nbpp.algorithms import NeuralBandit3

    # (switches, exp3 weights back to uniform?, models re-initialized per action)
    for kw, uniform, n_reinit in (({}, True, 5), ({"reinit_frac": 0.0}, True, 0), ({"reset_weights": False}, False, 5)):
        pol = NeuralBandit3(10, 4, reset=True, **kw)
        pol.logw[:] = -np.arange(15.0)
        before = pol.net.W1.copy()
        pol._forget()
        assert bool(np.all(pol.logw == 0)) == uniform
        changed = (np.abs(pol.net.W1 - before).sum(axis=(2, 3)) > 0).sum(axis=0)
        assert changed.tolist() == [n_reinit] * 4


def test_discounted_exp3_forgets():
    from nbpp.nonstationary import exp3

    plain, disc = np.zeros((1, 2)), np.zeros((1, 2))
    for lw, rho in ((plain, 1.0), (disc, 0.9)):
        for _ in range(200):
            exp3.update(lw, np.array([0]), exp3.probs(lw, 0.1), 1.0, 0.1, rho)
    assert plain[0, 1] < disc[0, 1] < 0


def test_nb2_has_one_exp3_and_nb1_one_model():
    from nbpp.algorithms import NeuralBandit1, NeuralBandit2, NeuralBandit3

    nb1, nb2, nb3 = (P(10, 4) for P in (NeuralBandit1, NeuralBandit2, NeuralBandit3))
    assert nb1.logw.shape == (1, 1) and nb2.logw.shape == (1, 15) and nb3.logw.shape == (4, 15)
    # same committee, so the same number of weights as nb3
    assert nb2.net.n_params() == nb3.net.n_params()
    # only the drawn model's weight moves
    x = np.ones(10)
    a = nb2.act(x)
    drawn = nb2._last[3][0]
    nb2.update(x, a, 1.0)
    assert np.flatnonzero(nb2.logw[0] == 0).tolist() == [drawn]
