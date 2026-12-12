"""Sigmoid MLP committees for contextual bandits.

`forward`/`update`/`exp3_probs` are small NumPy reference implementations used by
the unit tests. The experiment drivers `run_neural`/`run_linear` call the C
kernel in kernels.c, which implements exactly the same update. The learner is
passed only x and the selected scalar reward; counterfactual rewards/means are
read only for evaluation after the decision and update.
"""
import numpy as np
from .backend import lib, _c

MODES = {'nb2': 0, 'ua': 1, 'bootstrap_ts': 2, 'diag_neuralucb': 3, 'rwua': 4, 'leader': 5}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def forward(w, v, widths, x):
    m, k, h, d = w.shape
    hidden = np.zeros((m, k, h)); pred = np.zeros((m, k))
    for i in range(m):
        hid = sigmoid(w[i, :, :widths[i]] @ x)
        hidden[i, :, :widths[i]] = hid
        pred[i] = sigmoid((v[i, :, :widths[i]] * hid).sum(1))
    return hidden, pred


def update(w, v, widths, rates, x, a, r, p, hidden, pred, masks):
    """SGD on 0.5*(f-r)^2 divided by the behaviour propensity p (old output weights)."""
    for i in range(w.shape[0]):
        n = widths[i]
        delta = (pred[i, a] - r) * pred[i, a] * (1.0 - pred[i, a])
        step = rates[i] * masks[i] / p
        z = hidden[i, a, :n]
        dh = delta * v[i, a, :n] * z * (1 - z)
        w[i, a, :n] -= step * np.outer(dh, x)
        v[i, a, :n] -= step * delta * z


def exp3_probs(logw, gamma):
    z = np.exp(logw - np.max(logw))
    return (1.0 - gamma) * z / z.sum() + gamma / logw.size


def run_neural(X, rewards, means, w, v, widths, rates, mode, epsilon,
               beta, gamma_model, seed, bootstrap_q=1.0, ips=True,
               loss_rate=0.01, temperature=0.1, weight_floor=0.1, ips_cap=1e30,
               prop_mode=0):
    """See kernels.c for mode/prop_mode definitions. w, v are updated in place."""
    X, rewards, means = _c(X), _c(rewards), _c(means)
    T, K = rewards.shape; M, _, H, d = w.shape
    assert w.flags.c_contiguous and v.flags.c_contiguous and w.dtype == np.float64
    actions = np.zeros(T, np.int64); observed = np.zeros(T); regret = np.zeros(T)
    diag = np.zeros((T, 4))
    lib().run_neural(T, d, K, M, H, X, rewards, means, w, v, _c(widths, np.int64), _c(rates),
                     int(mode), float(epsilon), float(beta), float(gamma_model), int(seed) & (2**64 - 1),
                     float(bootstrap_q), int(bool(ips)), float(loss_rate), float(temperature),
                     float(weight_floor), float(ips_cap), int(prop_mode), actions, observed, regret, diag)
    return actions, observed, regret, diag


def run_linear(X, rewards, means, alpha, ridge, reset_period, seed=0):
    """Disjoint LinUCB with a bias feature. Optional periodic reset is blind to drift."""
    X, rewards, means = _c(X), _c(rewards), _c(means)
    T, K = rewards.shape
    actions = np.zeros(T, np.int64); observed = np.zeros(T); regret = np.zeros(T)
    lib().run_linear(T, X.shape[1], K, X, rewards, means, float(alpha), float(ridge),
                     int(reset_period), actions, observed, regret)
    return actions, observed, regret, np.zeros((T, 4))


def run_supervised(X, rewards, width, rate, seed):
    """Full-information online classifier (diagnostic upper bound, not a bandit)."""
    X, rewards = _c(X), _c(rewards); T, K = rewards.shape; d = X.shape[1]
    rng = np.random.default_rng(seed)
    W = rng.uniform(-.5, .5, (K, width, d)); V = rng.uniform(-.5, .5, (K, width))
    out = np.zeros(T, np.int64)
    lib().run_supervised(T, d, K, width, width, float(rate), X, rewards, W, V, out)
    return out
