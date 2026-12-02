"""Vectorised committee of one-hidden-layer perceptrons (Allesiardo et al., 2014).

Every network of every arm lives in a handful of flat arrays, so one forward
pass over the whole committee is a single matrix product (or, for sparse
binary contexts, a gather-and-sum over the active input rows).  Members of
an arm may have different hidden sizes; their hidden units are stored back
to back and reduced per member with ``np.add.reduceat``.

Network ``n = arm * M + member``.  Arms can be appended at run time, which is
how a new LLM joins the router.
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class MLPCommittee:
    """``K`` arms x ``M`` members of sigmoid MLPs with one hidden layer.

    Parameters
    ----------
    d : input dimension (number of binary features when ``sparse``).
    hidden_sizes, lrs : length-M sequences describing the members of each arm.
    sparse : contexts are given as integer arrays of active binary features.
    loss : ``"mse"`` (quadratic error, as in the paper) or ``"bce"``.
    init_scale : weights are drawn from U(-init_scale, init_scale) (paper: 0.5).
    """

    def __init__(self, d, n_arms, hidden_sizes, lrs, rng, sparse=False,
                 loss="mse", init_scale=0.5):
        self.d = d
        self.hs = np.asarray(hidden_sizes, dtype=int)
        self.lrs = np.asarray(lrs, dtype=float)
        self.M = len(self.hs)
        self.Hs = int(self.hs.sum())                   # hidden units per arm
        self.seg = np.repeat(np.arange(self.M), self.hs)  # member of each unit
        self._member_starts = np.concatenate([[0], np.cumsum(self.hs)[:-1]])
        self.rng = rng
        self.sparse = sparse
        self.loss = loss
        self.init_scale = init_scale
        self.K = 0
        self.W1 = np.zeros((d, 0))
        self.b1 = np.zeros(0)
        self.W2 = np.zeros(0)
        self.b2 = np.zeros(0)
        for _ in range(n_arms):
            self.add_arm()

    def add_arm(self, optimistic=None):
        """Append the networks of a new arm.  ``optimistic`` = p makes them
        start by predicting about p everywhere (small output weights, output
        bias logit(p)), so a greedy rule tries the new arm early."""
        s = self.init_scale
        u = lambda *shape: self.rng.uniform(-s, s, size=shape)
        W2, b2 = u(self.Hs), u(self.M)
        if optimistic is not None:
            W2 *= 0.1
            b2 = np.full(self.M, np.log(optimistic / (1.0 - optimistic)))
        self.W1 = np.concatenate([self.W1, u(self.d, self.Hs)], axis=1)
        self.b1 = np.concatenate([self.b1, u(self.Hs)])
        self.W2 = np.concatenate([self.W2, W2])
        self.b2 = np.concatenate([self.b2, b2])
        self.K += 1
        self._starts = (np.arange(self.K)[:, None] * self.Hs
                        + self._member_starts[None, :]).ravel()

    def forward(self, x):
        """Predicted rewards of shape (K, M); caches activations for ``backward``."""
        if self.sparse:
            a = self.W1[x].sum(axis=0) + self.b1
        else:
            a = x @ self.W1 + self.b1
        h = sigmoid(a)
        out = sigmoid(np.add.reduceat(h * self.W2, self._starts) + self.b2)
        self._h, self._out = h, out
        return out.reshape(self.K, self.M)

    def backward(self, x, arm, y, eta):
        """One SGD step on every member of ``arm`` towards target ``y``.

        ``eta`` (scalar or (M,)) is the per-member step: learning rate times
        any importance or bootstrap weight.  Relies on the activations cached
        by the preceding ``forward`` call on the same ``x``.
        """
        M, Hs = self.M, self.Hs
        units = slice(arm * Hs, (arm + 1) * Hs)
        nets = slice(arm * M, (arm + 1) * M)
        yhat = self._out[nets]
        if self.loss == "mse":
            dz = (yhat - y) * yhat * (1.0 - yhat)
        else:
            dz = yhat - y
        g = eta * dz                                   # (M,)
        gu = g[self.seg]                               # (Hs,)
        h = self._h[units]
        dh = gu * self.W2[units] * h * (1.0 - h)
        self.W2[units] -= gu * h
        self.b2[nets] -= g
        self.b1[units] -= dh
        if self.sparse:
            self.W1[x, units] -= dh
        else:
            self.W1[:, units] -= np.outer(x, dh)

    def backward_batch(self, X, arm, y, eta):
        """Minibatch SGD step on every member of ``arm`` (used for replay).

        X : (b, d) dense contexts, or (b, n_active) active-feature indices.
        y : (b,) targets.  eta : (b, M) per-sample, per-member step sizes.
        """
        M, Hs = self.M, self.Hs
        units = slice(arm * Hs, (arm + 1) * Hs)
        nets = slice(arm * M, (arm + 1) * M)
        if self.sparse:                                # one-hot the active indices
            Xd = np.zeros((len(X), self.d))
            Xd[np.arange(len(X))[:, None], X] = 1.0
            X = Xd
        W1u = self.W1[:, units]                        # view into W1
        h = sigmoid(X @ W1u + self.b1[units])          # (b, Hs)
        W2u = self.W2[units]
        yhat = sigmoid(np.add.reduceat(h * W2u, self._member_starts, axis=1) + self.b2[nets])
        if self.loss == "mse":
            dz = (yhat - y[:, None]) * yhat * (1.0 - yhat)
        else:
            dz = yhat - y[:, None]
        g = eta * dz                                   # (b, M)
        gu = g[:, self.seg]                            # (b, Hs)
        dh = gu * W2u * h * (1.0 - h)
        self.W2[units] -= (gu * h).sum(axis=0)
        self.b2[nets] -= g.sum(axis=0)
        self.b1[units] -= dh.sum(axis=0)
        W1u -= X.T @ dh
