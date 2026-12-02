"""EXP3 (Auer et al. 2002) over M experts, vectorized over I independent instances.

  P(m) = (1 - g) w_m / sum_i w_i + g / M
  on the chosen expert m:  w_m <- w_m * exp(g * r / (P(m) * M))

Weights are kept as log-weights and re-centred after each update, so they never
overflow however long the run is.
"""

from __future__ import annotations

import numpy as np


class Exp3:
    def __init__(self, n_experts: int, gamma: float = 0.1, n_instances: int = 1):
        if not 0 < gamma <= 1:
            raise ValueError("EXP3 gamma must be in (0, 1]")
        self.M, self.I, self.gamma = n_experts, n_instances, gamma
        self.logw = np.zeros((n_instances, n_experts))

    def weights(self) -> np.ndarray:
        """Normalized weights w / sum(w), shape (I, M)."""
        z = np.exp(self.logw - self.logw.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def probs(self) -> np.ndarray:
        """Sampling probabilities, shape (I, M); each row sums to 1."""
        return (1.0 - self.gamma) * self.weights() + self.gamma / self.M

    def sample(self, rng: np.random.Generator, p: np.ndarray | None = None) -> np.ndarray:
        """One expert per instance, shape (I,)."""
        p = self.probs() if p is None else p
        return sample_rows(p, rng)

    def update(self, instance: int, expert: int, reward: float, prob: float) -> None:
        self.logw[instance, expert] += self.gamma * reward / (prob * self.M)
        self.logw[instance] -= self.logw[instance].max()


def sample_rows(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one index per row of a (R, N) probability matrix (inverse CDF)."""
    cdf = np.cumsum(p, axis=1)
    u = rng.random(p.shape[0]) * cdf[:, -1]
    idx = (cdf <= u[:, None]).sum(axis=1)
    return np.minimum(idx, p.shape[1] - 1)


def sample_one(p: np.ndarray, rng: np.random.Generator) -> int:
    """Draw one index from a probability vector (inverse CDF, faster than rng.choice)."""
    cdf = np.cumsum(p)
    return min(int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right")), len(p) - 1)
