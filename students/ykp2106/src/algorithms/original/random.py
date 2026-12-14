"""Uniform-random baseline (REPRODUCTION BL2)."""
import numpy as np


class RandomPolicy:
    """Plays an action uniformly at random; learns nothing."""

    def __init__(self, n_actions: int, rng: np.random.Generator) -> None:
        self.K = n_actions
        self.rng = rng

    def select(self, active: np.ndarray, x: np.ndarray) -> int:
        return int(self.rng.integers(self.K))

    def update(self, active: np.ndarray, x: np.ndarray, action: int, reward: float) -> None:
        pass
