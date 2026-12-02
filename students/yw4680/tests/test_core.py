"""Fast checks: committee gradients, EXP3, and one short run of every policy.

    python -m pytest tests -q
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nbpp.algorithms import ALGOS, make_policy  # noqa: E402
from nbpp.exploration.exp3 import Exp3Bank  # noqa: E402
from nbpp.models.committee import MLPCommittee  # noqa: E402


def _loss(net, x, arm, y):
    out = net.forward(x)[arm]
    return 0.5 * ((out - y) ** 2)


def test_committee_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    net = MLPCommittee(6, 2, [3, 4], [1.0, 1.0], rng)
    x, arm, y = rng.normal(size=6), 1, 0.3
    before = {k: getattr(net, k).copy() for k in ("W1", "b1", "W2", "b2")}
    net.forward(x)
    net.backward(x, arm, y, np.ones(net.M))          # one step = minus the gradient
    steps = {k: before[k] - getattr(net, k) for k in before}
    for k in before:                                  # back to the original point
        setattr(net, k, before[k].copy())
    for name in ("W1", "b1", "W2", "b2"):
        step = steps[name]
        flat = getattr(net, name).reshape(-1)
        for i in np.flatnonzero(np.abs(step.reshape(-1)) > 1e-8)[:5]:
            eps = 1e-6
            flat[i] += eps
            up = _loss(net, x, arm, y).sum()
            flat[i] -= 2 * eps
            down = _loss(net, x, arm, y).sum()
            flat[i] += eps
            assert np.isclose(step.reshape(-1)[i], (up - down) / (2 * eps), rtol=1e-4, atol=1e-9)


def test_batch_update_equals_sum_of_single_updates_at_small_steps():
    rng = np.random.default_rng(1)
    a = MLPCommittee(5, 1, [4, 2], [1e-3, 1e-3], rng)
    b = MLPCommittee(5, 1, [4, 2], [1e-3, 1e-3], np.random.default_rng(1))
    b.W1, b.b1, b.W2, b.b2 = a.W1.copy(), a.b1.copy(), a.W2.copy(), a.b2.copy()
    X, y = rng.normal(size=(3, 5)), rng.random(3)
    a.backward_batch(X, 0, y, np.full((3, 2), 1e-3))
    for i in range(3):
        b.forward(X[i])
        b.backward(X[i], 0, y[i], np.full(2, 1e-3))
    assert np.allclose(a.W1, b.W1, atol=1e-7) and np.allclose(a.W2, b.W2, atol=1e-7)


def test_exp3_concentrates_on_best_expert():
    rng = np.random.default_rng(0)
    e = Exp3Bank(1, 3, 0.1, rng)
    for _ in range(3000):
        c = e.draw()
        e.update(c, float(c[0] == 2))
    assert e.probs()[0].argmax() == 2


def test_every_policy_runs_and_supports_new_arms():
    rng = np.random.default_rng(0)
    for name in ALGOS:
        p = make_policy(name, 8, 3, seed=0)
        for t in range(60):
            if t == 30 and hasattr(p, "add_arm"):
                p.add_arm()
            x = rng.normal(size=8)
            k = p.select(x)
            p.update(x, k, float(rng.random() < 0.5))
