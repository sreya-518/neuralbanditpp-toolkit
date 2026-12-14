"""Contextual Thompson Sampling with linear payoffs (Agrawal & Goyal, ICML 2013) -- REPRODUCTION BL5."""
import numpy as np


class ContextualTS:
    """Per-arm B_k = I + sum x x^T, f_k = sum r x, mu_k = B_k^-1 f_k.

    Samples mu~_k ~ N(mu_k, v^2 B_k^-1); only x^T mu~_k matters, which is exactly
    N(x^T mu_k, v^2 x^T B_k^-1 x), so one normal draw per arm is used.
    """

    def __init__(self, dim: int, n_actions: int, v: float, rng: np.random.Generator) -> None:
        self.K = n_actions
        self.v = v
        self.rng = rng
        self.B_inv = np.tile(np.eye(dim), (n_actions, 1, 1))
        self.f = np.zeros((n_actions, dim))

    def mean(self, k: int) -> np.ndarray:
        return self.B_inv[k] @ self.f[k]

    def sample_scores(self, x: np.ndarray) -> np.ndarray:
        Bx = np.einsum("kij,j->ki", self.B_inv, x)
        mu_x = np.einsum("ki,ki->k", self.f, Bx)
        var = np.maximum(Bx @ x, 0.0)
        return mu_x + self.v * np.sqrt(var) * self.rng.standard_normal(self.K)

    def select(self, active: np.ndarray, x: np.ndarray) -> int:
        return int(np.argmax(self.sample_scores(x)))

    def update(self, active: np.ndarray, x: np.ndarray, action: int, reward: float) -> None:
        Bi = self.B_inv[action]
        Bx = Bi @ x
        Bi -= np.outer(Bx, Bx) / (1.0 + x @ Bx)
        self.f[action] += reward * x
