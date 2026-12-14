"""EXP3 over models (NeuralBandit Section 4), kept in log-weight form."""
import numpy as np

from .common import sample_index


class Exp3:
    def __init__(self, n_arms: int, gamma: float, rng: np.random.Generator) -> None:
        self.n_arms = n_arms
        self.gamma = gamma
        self.rng = rng
        self.log_weights = np.zeros(n_arms)  # weights init 1 (Section 4)

    def probs(self) -> np.ndarray:
        """Eq. (2): P(m) = (1-gamma)*w_m/sum(w) + gamma/M, via max-subtracted softmax."""
        z = np.exp(self.log_weights - self.log_weights.max())
        return (1.0 - self.gamma) * z / z.sum() + self.gamma / self.n_arms

    def draw(self) -> int:
        return sample_index(self.probs(), self.rng)

    def update(self, arm: int, reward: float) -> None:
        """Eq. (3): w_i <- w_i * exp(gamma * 1[i=m] * y / (P(i)*M)), in log space."""
        p = self.probs()[arm]  # probability before the update
        self.log_weights[arm] += self.gamma * reward / (p * self.n_arms)
