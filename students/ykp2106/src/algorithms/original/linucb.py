"""LinUCB, disjoint model (Li et al. 2010, Algorithm 1) -- REPRODUCTION BL4."""
import numpy as np


class LinUCB:
    """Per-arm ridge regression with UCB; A_k = I + sum x x^T, b_k = sum r x."""

    def __init__(self, dim: int, n_actions: int, alpha: float) -> None:
        self.K = n_actions
        self.alpha = alpha
        self.A_inv = np.tile(np.eye(dim), (n_actions, 1, 1))
        self.b = np.zeros((n_actions, dim))

    def scores(self, x: np.ndarray) -> np.ndarray:
        """p_k = theta_k^T x + alpha sqrt(x^T A_k^-1 x), theta_k = A_k^-1 b_k."""
        Ax = np.einsum("kij,j->ki", self.A_inv, x)
        theta_x = np.einsum("ki,ki->k", self.b, Ax)  # A_inv symmetric: theta^T x = b^T A_inv x
        return theta_x + self.alpha * np.sqrt(np.maximum(Ax @ x, 0.0))

    def select(self, active: np.ndarray, x: np.ndarray) -> int:
        return int(np.argmax(self.scores(x)))  # ties -> lowest index

    def update(self, active: np.ndarray, x: np.ndarray, action: int, reward: float) -> None:
        Ai = self.A_inv[action]
        Ax = Ai @ x
        Ai -= np.outer(Ax, Ax) / (1.0 + x @ Ax)  # Sherman-Morrison
        self.b[action] += reward * x
