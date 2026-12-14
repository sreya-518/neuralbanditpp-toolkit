"""Always-one-LLM baseline (PLAN 4.3 method 2)."""
import numpy as np


class AlwaysArm:
    """Routes every prompt to a fixed arm; learns nothing."""

    uses_cost = True

    def __init__(self, n_arms: int, arm: int) -> None:
        self.K = n_arms
        self.arm = arm

    def select(self, active: np.ndarray, x: np.ndarray) -> int:
        return self.arm

    def update(self, active: np.ndarray, x: np.ndarray, action: int, reward: float, cost: float) -> None:
        pass
