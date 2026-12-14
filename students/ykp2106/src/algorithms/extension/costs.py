"""Online per-arm cost tracking (EXTENSION X5)."""
import math

import numpy as np


class CostEstimator:
    """Running mean of observed cost per arm; unseen arms count as 0 (optimistic)."""

    def __init__(self, n_arms: int) -> None:
        self.K = n_arms
        self._sum = np.zeros(n_arms)
        self._n = np.zeros(n_arms, dtype=np.int64)

    def update(self, arm: int, cost: float) -> None:
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("cost must be finite and >= 0")
        self._sum[arm] += cost
        self._n[arm] += 1

    def means(self) -> np.ndarray:
        return np.divide(self._sum, self._n, out=np.zeros(self.K), where=self._n > 0)

    def _scale(self) -> float:
        return float(self.means().max())

    def normalized(self) -> np.ndarray:
        s = self._scale()
        return self.means() / s if s > 0 else np.zeros(self.K)

    def normalize(self, cost: float) -> float:
        s = self._scale()
        return float(cost) / s if s > 0 else 0.0
