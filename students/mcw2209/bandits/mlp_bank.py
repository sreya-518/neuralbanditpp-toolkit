"""A bank of one-hidden-layer sigmoid MLPs: M models x K arms, trained by online SGD.

Each (model m, arm k) pair is an MLP  D -> C_m (sigmoid) -> 1 (sigmoid)  with
squared-error loss, as in NeuralBandit1. Models may have different hidden sizes
and learning rates.

Layout (no per-network Python objects):
  hidden units of all models are concatenated, H = sum_m C_m;
  `seg[h]` is the model owning hidden unit h, `starts[m]` its first unit.
  W1: (K, H, D)  input -> hidden
  W2: (K, H)     hidden -> output
  b1: (K, H), b2: (K, M)  biases, only used if bias=True (paper: none, N = D*C + C).

Inputs are sparse (12 of 94 Covertype features are 1), so the forward pass and the
input-layer gradient only touch the nonzero columns of x. This is exact for any x.
"""

from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # overflow-free, exact


class MLPBank:
    def __init__(
        self,
        n_features: int,
        n_arms: int,
        hidden_sizes: list[int],
        lrs: list[float],
        rng: np.random.Generator,
        init_scale: float = 0.5,
        bias: bool = False,
    ):
        if len(hidden_sizes) != len(lrs):
            raise ValueError("hidden_sizes and lrs must have equal length")
        if min(hidden_sizes) < 1:
            raise ValueError("hidden sizes must be >= 1")
        self.D, self.K, self.M = n_features, n_arms, len(hidden_sizes)
        self.hidden_sizes = np.asarray(hidden_sizes, dtype=np.int64)
        self.lrs = np.asarray(lrs, dtype=np.float64)
        self.seg = np.repeat(np.arange(self.M), self.hidden_sizes)
        self.starts = np.concatenate([[0], np.cumsum(self.hidden_sizes)[:-1]])
        self.H = int(self.hidden_sizes.sum())
        self.bias = bias

        u = lambda *s: rng.uniform(-init_scale, init_scale, size=s)
        self.W1 = u(self.K, self.H, self.D)
        self.W2 = u(self.K, self.H)
        if bias:
            self.b1 = u(self.K, self.H)
            self.b2 = u(self.K, self.M)
        else:
            self.b1 = np.zeros((self.K, self.H))
            self.b2 = np.zeros((self.K, self.M))

        self._x = None  # cache of the last forward pass

    # ------------------------------------------------------------------ forward
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Outputs for every (model, arm): shape (M, K). Caches activations for update."""
        nz = np.flatnonzero(x)
        xv = x[nz].astype(np.float64)
        a1 = self.W1[:, :, nz] @ xv + self.b1  # (K, H)
        h = sigmoid(a1)
        z2 = np.add.reduceat(self.W2 * h, self.starts, axis=1) + self.b2  # (K, M)
        out = sigmoid(z2)
        self._x, self._nz, self._xv, self._h, self._out = x, nz, xv, h, out
        return out.T

    # ------------------------------------------------------------------- update
    def update(self, x: np.ndarray, arm: int, reward: float, scale) -> None:
        """One SGD step on arm `arm` of every model, loss 0.5 (out - reward)^2.

        `scale` (scalar or (M,)) multiplies each model's learning rate; this is
        where the importance weight 1/P(arm) enters. A model with scale 0 is untouched.
        """
        if self._x is not x:
            self.forward(x)
        k = arm
        nz, xv = self._nz, self._xv
        h = self._h[k]  # (H,)
        out = self._out[k]  # (M,)

        step = self.lrs * np.broadcast_to(np.asarray(scale, dtype=np.float64), (self.M,))
        d2 = (out - reward) * out * (1.0 - out)  # dL/dz2, (M,)
        d2h = d2[self.seg]  # (H,)
        d1 = d2h * self.W2[k] * h * (1.0 - h)  # dL/da1, (H,)  (uses pre-update W2)
        sh = step[self.seg]  # (H,)

        self.W2[k] -= sh * d2h * h
        W1k = self.W1[k]
        W1k[:, nz] -= np.outer(sh * d1, xv)
        if self.bias:
            self.b2[k] -= step * d2
            self.b1[k] -= sh * d1
        self._x = None  # weights changed; invalidate cache

    # ----------------------------------------------------------------- helpers
    def loss(self, x: np.ndarray, rewards: np.ndarray) -> np.ndarray:
        """0.5 (out - r_k)^2 for every (model, arm); rewards has shape (K,). Test helper."""
        out = self.forward(x)
        return 0.5 * (out - rewards[None, :]) ** 2
