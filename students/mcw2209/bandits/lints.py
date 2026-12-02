"""Linear Thompson sampling (Agrawal & Goyal 2013), disjoint models per arm.

Sample mu_k ~ N(theta_k, v^2 A_k^{-1}) and play argmax_k mu_k . x. Only the scalar
mu_k . x is needed, and it is exactly N(theta_k . x, v^2 x^T A_k^{-1} x), so we draw
one normal per arm instead of a full d-dimensional sample.

v: either a number, or "theory" for the paper's  v = R sqrt(24/eps * d * ln(1/delta)),
with eps = 1/ln(T) by default.
"""

from __future__ import annotations

import math

import numpy as np

from .linear import RidgeArms, argmax_random_tie


def theory_v(d: int, horizon: int, R: float = 1.0, delta: float = 0.05, eps: float | None = None) -> float:
    eps = 1.0 / math.log(horizon) if eps is None else eps
    return R * math.sqrt(24.0 / eps * d * math.log(1.0 / delta))


class LinTS(RidgeArms):
    def __init__(self, n_features, n_arms, rng, v: float | str = 0.5, R: float = 1.0,
                 delta: float = 0.05, eps: float | None = None, horizon: int = 2_500_000,
                 reg: float = 1.0, refresh_every: int = 50_000):
        super().__init__(n_features, n_arms, rng, reg, refresh_every)
        self.v = theory_v(n_features, horizon, R, delta, eps) if v == "theory" else float(v)

    def select(self, x):
        mean, var = self.mean_and_var(x)
        s = mean + self.v * np.sqrt(var) * self.rng.standard_normal(self.K)
        arm = argmax_random_tie(s, self.rng)
        return arm, float("nan")  # marginal probability has no closed form; unused
