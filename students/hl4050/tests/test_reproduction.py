import numpy as np
import pytest

from ncb import committee as C
from ncb.linear_refresh import delayed_linear
from ncb.runner import RunSpec, run_one
from test_core import tiny_dataset


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("select", ["exp3", "exp3_per_arm"])
def test_printed_zero_exploration_is_plain(seed, select):
    ds, _ = tiny_dataset()
    p = dict(hidden=[3, 5], lrs=[.2, .7], gamma=0., select=select)
    logs = [run_one(ds, RunSpec("check", "committee", dict(p, ipw=mode),
                                seed=seed, horizon=200, log_every=5))
            for mode in ["none", "printed_drawn"]]
    for key in set(logs[0]) - {"seconds"}:
        np.testing.assert_array_equal(logs[0][key], logs[1][key])


@pytest.mark.parametrize("mode,arm,greedy,eligible", [
    (C.IPW_PRINTED_DRAWN, 1, 0, [False, False]),
    (C.IPW_PRINTED_DRAWN, 0, 0, [True, True]),
    (C.IPW_PRINTED_PER_MODEL, 1, 0, [False, True]),
])
def test_printed_network_changes(mode, arm, greedy, eligible):
    # Both members have one hidden unit. Their greedy arms differ.
    ini1 = np.array([[[.2, .25]], [[.3, .35]]])
    ini2 = np.array([[.45, -.2], [-.48, .26]])
    offsets, cols, values = np.array([0, 1, 2]), np.array([0]), np.array([1.])
    hid, out = np.empty((2, 2)), np.empty((2, 2))
    C.forward_all(ini1, ini2, offsets, cols, values, 0, 1, np.empty(2), hid, out)
    assert list(out.argmax(axis=1)) == [0, 1]
    rates = np.array([.2, .5])
    steps = np.empty_like(rates)
    C.printed_steps(out, arm, greedy, .2, mode, rates, steps)
    after = []
    for size in (rates, steps):
        w1, w2 = ini1.copy(), ini2.copy()
        C.backward_arm(w1, w2, offsets, cols, values, 0, 1, hid, out, arm, 1.,
                       size, np.zeros(2, dtype=np.int64), np.empty(2))
        after.append((w1, w2))
    for orig, plain, printed in zip((ini1, ini2), *after):
        np.testing.assert_array_equal(printed[1-arm], orig[1-arm])
        for m, changes in enumerate(eligible):
            if changes:
                delta = plain[arm, ..., m] - orig[arm, ..., m]
                assert np.any(delta != 0.)
                np.testing.assert_allclose(printed[arm, ..., m] - orig[arm, ..., m], delta / .9)
            else:
                np.testing.assert_array_equal(printed[..., m], orig[..., m])


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("thompson", [True, False])
def test_global_refresh_vs_batch_ridge(seed, thompson):
    ds, x = tiny_dataset(n=40, d=3, k=2)
    rng = np.random.RandomState(seed)
    gram = np.repeat(np.eye(3)[None], 2, axis=0)
    rhs = np.zeros((2, 3))
    expected = []
    for t in range(40):
        if t % 8 == 0:
            inv = np.linalg.inv(gram)
            beta = np.einsum('kij,kj->ki', inv, rhs)
        sd = np.sqrt(np.einsum('i,kij,j->k', x[t], inv, x[t]))
        arm = np.argmax(beta @ x[t] + .1 * sd * (rng.randn(2) if thompson else 1))
        y = int(arm == (ds.labels[t] + t // 11) % 2)
        expected.append(arm)
        gram[arm] += np.outer(x[t], x[t])
        rhs[arm] += y*x[t]
    _, observed = delayed_linear(ds.indptr, ds.indices, ds.values, ds.labels, 2, 3,
                                 40, 0, 11, seed, thompson, .1, 1., 8, 1, True)
    np.testing.assert_array_equal(expected, observed)


@pytest.mark.parametrize("selector", [C.SEL_EXP3_JOINT, C.SEL_EXP3_PER_ARM])
def test_frozen_marginal_probability_enumerates_draws(selector):
    from itertools import product
    predictions = np.array([[.5, .4, .5], [.3, .6, .5]])
    weights = np.array([[.2, .8], [.7, .3], [.4, .6]])
    expected = np.zeros(3)
    if selector == C.SEL_EXP3_JOINT:
        for m in range(2):
            expected[np.argmax(predictions[m])] += weights[0, m]
    else:
        for drawn in product(range(2), repeat=3):
            mass = np.prod([weights[k, drawn[k]] for k in range(3)])
            winner = np.argmax([predictions[drawn[k], k] for k in range(3)])
            expected[winner] += mass
    for arm in range(3):
        np.testing.assert_allclose(C.marginal_action_probability(predictions, weights, arm, .005, selector),
                                   .005 / 3 + .995 * expected[arm])


def test_selected_only_changes_one_members_played_network():
    h = np.array([1, 2])
    w1, w2 = C.init_weights(2, 1, h, 0, .5)
    base1, base2 = w1.copy(), w2.copy()
    offsets = np.array([0, 1, 3])
    hid, out = np.empty((2, 3)), np.empty((2, 2))
    cols, values = np.array([0]), np.array([1.])
    C.forward_all(w1, w2, offsets, cols, values, 0, 1, np.empty(3), hid, out)
    C.backward_arm(w1, w2, offsets, cols, values, 0, 1, hid, out, 0, 1.,
                   np.ones(2), np.zeros(2, dtype=np.int64), np.empty(3), 1)
    for before, after in [(base1,w1),(base2,w2)]:
        np.testing.assert_array_equal(before[..., 0], after[..., 0])
        np.testing.assert_array_equal(before[1], after[1])
        assert np.any(before[0, ..., 1:] != after[0, ..., 1:])
