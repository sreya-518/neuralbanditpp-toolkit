"""Disjoint LinUCB (Li et al., 2010, Alg. 1) with Sherman-Morrison inverse updates."""
import numpy as np


class DisjointRidge:
    """Per-arm ridge regression on binary contexts given as active-feature indices."""

    def __init__(self, n_arms, n_features):
        self.A_inv = np.tile(np.eye(n_features), (n_arms, 1, 1))
        self.b = np.zeros((n_arms, n_features))
        self.theta = np.zeros((n_arms, n_features))

    def mean_and_width(self, x):
        """Per-arm x.theta_k and x^T A_k^-1 x."""
        mean = self.theta[:, x].sum(axis=1)
        width = self.A_inv[:, x[:, None], x].sum(axis=(1, 2))
        return mean, np.maximum(width, 0.0)

    def update(self, x, arm, reward):
        A_inv = self.A_inv[arm]
        u = A_inv[:, x].sum(axis=1)
        A_inv -= np.outer(u, u) / (1.0 + u[x].sum())
        self.b[arm, x] += reward
        self.theta[arm] = A_inv @ self.b[arm]


class LinUCB(DisjointRidge):
    def __init__(self, n_arms, n_features, alpha):
        super().__init__(n_arms, n_features)
        self.alpha = alpha

    def act(self, x):
        mean, width = self.mean_and_width(x)
        return int(np.argmax(mean + self.alpha * np.sqrt(width)))
