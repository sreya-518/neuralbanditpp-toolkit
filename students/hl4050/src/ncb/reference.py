"""Slow, readable NumPy reference implementations used to test the compiled kernels.

Nothing here is used in the experiments.  The functions restate the equations of
Allesiardo et al. (2014) and of the baselines as directly as possible, so that
the tests in ``tests/`` can check the optimised code against them.
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def mlp_forward(W1, W2, x):
    """One network: ``W1`` (n_features, C), ``W2`` (C,), dense context ``x``.

    Returns the hidden activations and the scalar output.
    """
    hid = sigmoid(x @ W1)
    return hid, float(sigmoid(hid @ W2))


def mlp_loss(W1, W2, x, target, loss="squared"):
    _, out = mlp_forward(W1, W2, x)
    if loss == "squared":
        return 0.5 * (out - target) ** 2
    return -(target * np.log(out) + (1.0 - target) * np.log(1.0 - out))


def mlp_gradients(W1, W2, x, target, loss="squared"):
    """Analytic gradients of :func:`mlp_loss` with respect to ``W1`` and ``W2``."""
    hid, out = mlp_forward(W1, W2, x)
    d_out = (out - target) * out * (1.0 - out) if loss == "squared" else (out - target)
    gW2 = d_out * hid
    d_hid = d_out * W2 * hid * (1.0 - hid)
    gW1 = np.outer(x, d_hid)
    return gW1, gW2


def numerical_gradients(W1, W2, x, target, loss="squared", eps=1e-6):
    """Central finite differences of :func:`mlp_loss`."""
    gW1 = np.zeros_like(W1)
    gW2 = np.zeros_like(W2)
    for idx in np.ndindex(W1.shape):
        old = W1[idx]
        W1[idx] = old + eps
        lp = mlp_loss(W1, W2, x, target, loss)
        W1[idx] = old - eps
        lm = mlp_loss(W1, W2, x, target, loss)
        W1[idx] = old
        gW1[idx] = (lp - lm) / (2 * eps)
    for idx in np.ndindex(W2.shape):
        old = W2[idx]
        W2[idx] = old + eps
        lp = mlp_loss(W1, W2, x, target, loss)
        W2[idx] = old - eps
        lm = mlp_loss(W1, W2, x, target, loss)
        W2[idx] = old
        gW2[idx] = (lp - lm) / (2 * eps)
    return gW1, gW2


def uniform_exploration(scores, gamma):
    """P(k) = (1 - gamma) 1[k = argmax] + gamma / K (Allesiardo et al., 2014)."""
    K = len(scores)
    p = np.full(K, gamma / K)
    p[int(np.argmax(scores))] += 1.0 - gamma
    return p


def inverse_gap_weighting(scores, gamma):
    """p(k) = 1 / (K + gamma (max - score_k)) for k != argmax, rest on the argmax."""
    scores = np.asarray(scores, dtype=float)
    K = len(scores)
    best = int(np.argmax(scores))
    p = 1.0 / (K + gamma * (scores[best] - scores))
    p[best] = 0.0
    p[best] = 1.0 - p.sum()
    return p


def exp3_probabilities(weights, gamma_model):
    """Eq. (2) of Allesiardo et al. (2014)."""
    w = np.asarray(weights, dtype=float)
    return (1.0 - gamma_model) * w / w.sum() + gamma_model / len(w)


def exp3_update(weights, probs, chosen, reward, gamma_model):
    """Eq. (3) of Allesiardo et al. (2014): only the chosen model's weight changes."""
    w = np.array(weights, dtype=float)
    w[chosen] *= np.exp(gamma_model * reward / (probs[chosen] * len(w)))
    return w


def fixed_share_update(weights, predictions, outcome, eta, alpha):
    """Exponentially weighted update on squared loss followed by fixed-share mixing.

    ``v_m  = w_m exp(-eta (pred_m - outcome)^2) / Z`` and ``w'_m = (1 - alpha) v_m + alpha / M``
    (Herbster & Warmuth, 1998).
    """
    w = np.asarray(weights, dtype=float)
    v = w * np.exp(-eta * (np.asarray(predictions) - outcome) ** 2)
    v /= v.sum()
    return (1.0 - alpha) * v + alpha / len(w)


class DenseLinUCB:
    """Disjoint LinUCB with explicit matrix inversion (reference for ``linear.run_linear``)."""

    def __init__(self, n_arms, d, alpha, ridge=1.0):
        self.A = np.stack([ridge * np.eye(d) for _ in range(n_arms)])
        self.b = np.zeros((n_arms, d))
        self.alpha = alpha

    def scores(self, x):
        out = []
        for A, b in zip(self.A, self.b):
            Ainv = np.linalg.inv(A)
            theta = Ainv @ b
            out.append(theta @ x + self.alpha * np.sqrt(x @ Ainv @ x))
        return np.array(out)

    def update(self, arm, x, reward):
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
