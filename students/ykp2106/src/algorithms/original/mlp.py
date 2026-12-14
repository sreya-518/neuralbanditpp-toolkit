"""Bank of no-bias, one-hidden-layer sigmoid nets (NeuralBandit Section 3, Alg. 1, Eq. (1)).

For every model m (hidden size C_m, step lr_m) there is one network per action k.
Storage is flat float64: W1[off1[m] + (k*dim + d)*C_m + c], W2[off2[m] + k*C_m + c].
Inputs are binary, so the hidden pre-activation sums the rows of W1 at the active indices.
"""
from typing import Sequence, Tuple

import numpy as np
from numba import njit


@njit(cache=True)
def _predict(W1, W2, off1, off2, Cs, dim, models, active):
    K = models.shape[0]
    out = np.empty(K)
    for k in range(K):
        m = models[k]
        C = Cs[m]
        b1 = off1[m] + k * dim * C
        b2 = off2[m] + k * C
        z = 0.0
        for c in range(C):
            s = 0.0
            for i in range(active.shape[0]):
                s += W1[b1 + active[i] * C + c]
            z += W2[b2 + c] / (1.0 + np.exp(-s))
        out[k] = 1.0 / (1.0 + np.exp(-z))
    return out


@njit(cache=True)
def _update(W1, W2, off1, off2, Cs, lrs, dim, k, active, reward, inv_prob):
    # Eq. (1): w <- w - (lambda / P) * grad of 0.5*(y - y_hat)^2, on network k of every model.
    h = np.empty(Cs.max())
    for m in range(Cs.shape[0]):
        C = Cs[m]
        b1 = off1[m] + k * dim * C
        b2 = off2[m] + k * C
        z = 0.0
        for c in range(C):
            s = 0.0
            for i in range(active.shape[0]):
                s += W1[b1 + active[i] * C + c]
            h[c] = 1.0 / (1.0 + np.exp(-s))
            z += W2[b2 + c] * h[c]
        yhat = 1.0 / (1.0 + np.exp(-z))
        step = lrs[m] * inv_prob
        d_o = (reward - yhat) * yhat * (1.0 - yhat)
        for c in range(C):
            d_h = d_o * W2[b2 + c] * h[c] * (1.0 - h[c])  # pre-update w2
            W2[b2 + c] += step * d_o * h[c]
            for i in range(active.shape[0]):
                W1[b1 + active[i] * C + c] += step * d_h


class MLPBank:
    def __init__(self, dim: int, n_actions: int, hidden_sizes: Sequence[int],
                 lrs: Sequence[float], rng: np.random.Generator) -> None:
        if len(hidden_sizes) != len(lrs):
            raise ValueError("hidden_sizes and lrs must have the same length")
        for C, lr in zip(hidden_sizes, lrs):
            if C < 1:
                raise ValueError("hidden size must be >= 1")
            if not 0.0 < lr <= 1.0:  # N13: lambda in (0, 1]
                raise ValueError("learning rate must be in (0, 1]")
        self.dim = dim
        self.n_actions = n_actions
        self.n_models = len(hidden_sizes)
        self.Cs = np.asarray(hidden_sizes, dtype=np.int64)
        self.lrs = np.asarray(lrs, dtype=np.float64)
        sz1 = n_actions * dim * self.Cs
        sz2 = n_actions * self.Cs
        self.off1 = np.concatenate(([0], np.cumsum(sz1)[:-1])).astype(np.int64)
        self.off2 = np.concatenate(([0], np.cumsum(sz2)[:-1])).astype(np.int64)
        self.W1 = np.empty(int(sz1.sum()))
        self.W2 = np.empty(int(sz2.sum()))
        for m in range(self.n_models):  # N7: U(-0.5, 0.5); order model -> action -> (W1, w2)
            C = int(self.Cs[m])
            for k in range(n_actions):
                a = self.off1[m] + k * dim * C
                self.W1[a:a + dim * C] = rng.uniform(-0.5, 0.5, dim * C)
                b = self.off2[m] + k * C
                self.W2[b:b + C] = rng.uniform(-0.5, 0.5, C)

    def n_params(self, m: int) -> int:
        C = int(self.Cs[m])
        return self.dim * C + C

    def _check_active(self, active: np.ndarray) -> np.ndarray:
        a = np.asarray(active)
        if a.size and (a.min() < 0 or a.max() >= self.dim):
            raise ValueError(f"active indices must lie in [0, {self.dim})")
        return a

    def predict(self, models: np.ndarray, active: np.ndarray) -> np.ndarray:
        models = np.asarray(models)
        if models.shape != (self.n_actions,):
            raise ValueError(f"models must have length n_actions={self.n_actions}")
        if models.size and (models.min() < 0 or models.max() >= self.n_models):
            raise ValueError(f"model indices must lie in [0, {self.n_models})")
        active = self._check_active(active)
        return _predict(self.W1, self.W2, self.off1, self.off2, self.Cs, self.dim,
                        np.ascontiguousarray(models, dtype=np.int64),
                        np.ascontiguousarray(active, dtype=np.int32))

    def update(self, action: int, active: np.ndarray, reward: float, inv_prob: float) -> None:
        if not 0 <= int(action) < self.n_actions:
            raise ValueError(f"action must lie in [0, {self.n_actions})")
        active = self._check_active(active)
        _update(self.W1, self.W2, self.off1, self.off2, self.Cs, self.lrs, self.dim,
                int(action), np.ascontiguousarray(active, dtype=np.int32),
                float(reward), float(inv_prob))

    def get_weights(self, m: int, k: int) -> Tuple[np.ndarray, np.ndarray]:
        C = int(self.Cs[m])
        a = self.off1[m] + k * self.dim * C
        b = self.off2[m] + k * C
        return (self.W1[a:a + self.dim * C].reshape(self.dim, C).copy(), self.W2[b:b + C].copy())

    def set_weights(self, m: int, k: int, W1: np.ndarray, w2: np.ndarray) -> None:
        C = int(self.Cs[m])
        a = self.off1[m] + k * self.dim * C
        b = self.off2[m] + k * C
        self.W1[a:a + self.dim * C] = np.asarray(W1, dtype=np.float64).reshape(-1)
        self.W2[b:b + C] = w2
