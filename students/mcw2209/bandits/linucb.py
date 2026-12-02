"""LinUCB with disjoint linear models (Li, Chu, Langford, Schapire 2010, Algorithm 1).

  p_k = theta_k . x + alpha * sqrt(x^T A_k^{-1} x),  play argmax (ties broken at random).

Default alpha = 1 + sqrt(ln(2/delta) / 2) from the original paper, with delta = 0.05.
"""

from __future__ import annotations

import math

from .linear import RidgeArms, argmax_random_tie


def alpha_from_delta(delta: float) -> float:
    return 1.0 + math.sqrt(math.log(2.0 / delta) / 2.0)


class LinUCB(RidgeArms):
    def __init__(self, n_features, n_arms, rng, alpha: float | None = None, delta: float = 0.05,
                 reg: float = 1.0, refresh_every: int = 50_000):
        super().__init__(n_features, n_arms, rng, reg, refresh_every)
        self.alpha = alpha_from_delta(delta) if alpha is None else float(alpha)

    def select(self, x):
        mean, var = self.mean_and_var(x)
        arm = argmax_random_tie(mean + self.alpha * (var ** 0.5), self.rng)
        return arm, 1.0  # deterministic given the history (up to tie-breaking)
