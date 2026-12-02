"""Shared ridge-regression state for the disjoint linear bandits (LinUCB, linear TS).

Per arm k:  A_k = I + sum x x^T,  b_k = sum r x,  theta_k = A_k^{-1} b_k.
A_k^{-1} is maintained by Sherman-Morrison and recomputed exactly from A_k every
`refresh_every` updates of that arm, to stop floating-point drift. Contexts are
sparse, so x^T A^{-1} x only needs the (nnz x nnz) sub-block.
"""

from __future__ import annotations

import numpy as np

from .base import Bandit


def argmax_random_tie(s: np.ndarray, rng: np.random.Generator) -> int:
    best = np.flatnonzero(s == s.max())
    return int(best[0]) if len(best) == 1 else int(rng.choice(best))


class RidgeArms(Bandit):
    def __init__(self, n_features: int, n_arms: int, rng: np.random.Generator,
                 reg: float = 1.0, refresh_every: int = 50_000):
        self.n_arms = self.K = n_arms
        self.d = n_features
        self.rng = rng
        self.refresh_every = refresh_every
        eye = np.eye(n_features)
        self.A = np.tile(reg * eye, (n_arms, 1, 1))
        self.A_inv = np.tile(eye / reg, (n_arms, 1, 1))
        self.b = np.zeros((n_arms, n_features))
        self.theta = np.zeros((n_arms, n_features))
        self.n_updates = np.zeros(n_arms, dtype=np.int64)

    def mean_and_var(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """theta_k . x and x^T A_k^{-1} x for every arm, shape (K,) each."""
        nz = np.flatnonzero(x)
        xv = x[nz].astype(np.float64)
        mean = self.theta[:, nz] @ xv
        sub = self.A_inv[:, nz[:, None], nz]  # (K, nnz, nnz)
        var = np.einsum("kij,i,j->k", sub, xv, xv)
        return mean, np.maximum(var, 0.0)

    def update(self, x, arm, reward, prob=None):
        k = arm
        nz = np.flatnonzero(x)
        xv = x[nz].astype(np.float64)
        Ainv = self.A_inv[k]
        u = Ainv[:, nz] @ xv  # A^{-1} x  (A^{-1} symmetric)
        Ainv -= np.outer(u, u) / (1.0 + xv @ u[nz])
        self.A[k][nz[:, None], nz] += np.outer(xv, xv)
        self.b[k, nz] += reward * xv
        self.n_updates[k] += 1
        if self.n_updates[k] % self.refresh_every == 0:
            self.A_inv[k] = np.linalg.inv(self.A[k])
        self.theta[k] = self.A_inv[k] @ self.b[k]
