"""NeuralBandit1 (Algorithm 1): one network per action, eps-greedy with importance-weighted updates."""
import numpy as np

from .common import explore_probs, sample_index, update_predicted_arm
from .mlp import MLPBank


class NeuralBandit1:
    def __init__(self, dim: int, n_actions: int, hidden: int, lr: float,
                 rng: np.random.Generator, gamma: float = 0.005) -> None:
        self.n_actions = n_actions
        self.gamma = gamma
        self.rng = rng
        self.bank = MLPBank(dim, n_actions, (hidden,), (lr,), rng)
        self._models = np.zeros(n_actions, dtype=np.int64)
        self.last_probs = np.full(n_actions, 1.0 / n_actions)
        self.last_best = 0

    def select(self, active: np.ndarray, x: np.ndarray) -> int:
        scores = self.bank.predict(self._models, active)
        self.last_best = int(np.argmax(scores))  # k_hat_t
        self.last_probs = explore_probs(scores, self.gamma)  # Alg. 1, P_t(k)
        return sample_index(self.last_probs, self.rng)

    def update(self, active: np.ndarray, x: np.ndarray, action: int, reward: float) -> None:
        # Eq. (1) / Theorem 1: update only the predicted arm k_hat_t (REPRODUCTION N12).
        update_predicted_arm(self.bank, active, action, self.last_best, reward, self.last_probs)
