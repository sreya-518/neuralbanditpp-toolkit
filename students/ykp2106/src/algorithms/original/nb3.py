"""NeuralBandit3 (Algorithm 3): one EXP3 per action, each choosing the model scoring that action."""
import numpy as np

from .common import explore_probs, sample_index, update_predicted_arm
from .exp3 import Exp3
from .mlp import MLPBank
from .nb2 import MODEL_GRID


class NeuralBandit3:
    def __init__(self, dim: int, n_actions: int, rng: np.random.Generator, gamma: float = 0.005,
                 gamma_model: float = 0.1, grid: tuple[tuple[int, float], ...] = MODEL_GRID) -> None:
        self.n_actions = n_actions
        self.gamma = gamma
        self.gamma_model = gamma_model
        self.rng = rng
        self.bank = MLPBank(dim, n_actions, [h for h, _ in grid], [l for _, l in grid], rng)
        self.exp3s = [Exp3(len(grid), gamma_model, rng) for _ in range(n_actions)]
        self.last_models = np.zeros(n_actions, dtype=np.int64)
        self.last_probs = np.full(n_actions, 1.0 / n_actions)
        self.last_best = 0

    def select(self, active: np.ndarray, x: np.ndarray) -> int:
        for k, e in enumerate(self.exp3s):  # Alg. 3: model m_k ~ EXP3_k
            self.last_models[k] = e.draw()
        scores = self.bank.predict(self.last_models, active)
        self.last_best = int(np.argmax(scores))  # k_hat_t
        self.last_probs = explore_probs(scores, self.gamma)
        return sample_index(self.last_probs, self.rng)

    def update(self, active: np.ndarray, x: np.ndarray, action: int, reward: float) -> None:
        # Eq. (1) / Theorem 1: update only the predicted arm k_hat_t (REPRODUCTION N12).
        update_predicted_arm(self.bank, active, action, self.last_best, reward, self.last_probs)
        self.exp3s[action].update(int(self.last_models[action]), reward)  # Eq. (3); B3-6: played action only
