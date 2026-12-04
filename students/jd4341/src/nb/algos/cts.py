"""Contextual Thompson Sampling (Agrawal & Goyal, 2013) with disjoint per-arm linear models."""
import numpy as np

from nb.algos.linucb import DisjointRidge


class CTS(DisjointRidge):
    def __init__(self, n_arms, n_features, v, rng):
        super().__init__(n_arms, n_features)
        self.v = v
        self.rng = rng

    def act(self, x):
        mean, width = self.mean_and_width(x)
        # The decision depends on mu_k only through x.mu_k ~ N(x.mu_hat_k, v^2 x^T B_k^-1 x), so
        # sampling that scalar per arm is exactly equivalent to sampling mu_k.
        noise = self.rng.standard_normal(len(mean))
        return int(np.argmax(mean + self.v * np.sqrt(width) * noise))
