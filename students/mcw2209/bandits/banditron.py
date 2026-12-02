"""Banditron (Kakade, Shalev-Shwartz, Tewari 2008).

  y_hat = argmax_k (W x)_k;  P(k) = (1 - gamma) 1[k = y_hat] + gamma / K;  draw y_tilde ~ P.
  Update: W[y_hat] -= x;  if y_tilde was correct, W[y_tilde] += x / P(y_tilde).
"""

from __future__ import annotations

import numpy as np

from .base import Bandit
from .exp3 import sample_one
from .linear import argmax_random_tie


class Banditron(Bandit):
    def __init__(self, n_features, n_arms, rng, gamma: float = 0.005):
        self.n_arms = self.K = n_arms
        self.rng = rng
        self.gamma = gamma
        self.W = np.zeros((n_arms, n_features))
        self._y_hat = None

    def probs(self, x):
        nz = np.flatnonzero(x)
        s = self.W[:, nz] @ x[nz]
        y_hat = argmax_random_tie(s, self.rng)
        p = np.full(self.K, self.gamma / self.K)
        p[y_hat] += 1.0 - self.gamma
        return p, y_hat

    def select(self, x):
        p, self._y_hat = self.probs(x)
        arm = sample_one(p, self.rng)
        return arm, float(p[arm])

    def update(self, x, arm, reward, prob):
        nz = np.flatnonzero(x)
        xv = x[nz].astype(np.float64)
        self.W[self._y_hat, nz] -= xv
        if reward:
            self.W[arm, nz] += xv / prob
