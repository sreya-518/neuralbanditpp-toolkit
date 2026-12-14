"""NeuralBandit2 (Algorithm 2): one EXP3 over M models; the drawn model picks the action."""
import itertools

import numpy as np

from .common import explore_probs, sample_index, update_predicted_arm
from .exp3 import Exp3
from .mlp import MLPBank

# Section 5: hidden {1,5,25,50,100} x lambda {0.01,0.1,1}; hidden-major, 15 models.
MODEL_GRID: tuple[tuple[int, float], ...] = tuple(itertools.product((1, 5, 25, 50, 100), (0.01, 0.1, 1.0)))


class NeuralBandit2:
    def __init__(self, dim: int, n_actions: int, rng: np.random.Generator, gamma: float = 0.005,
                 gamma_model: float = 0.1, grid: tuple[tuple[int, float], ...] = MODEL_GRID) -> None:
        self.n_actions = n_actions
        self.gamma = gamma
        self.gamma_model = gamma_model
        self.rng = rng
        self.bank = MLPBank(dim, n_actions, [h for h, _ in grid], [l for _, l in grid], rng)
        self.exp3 = Exp3(len(grid), gamma_model, rng)
        self.last_model = 0
        self.last_probs = np.full(n_actions, 1.0 / n_actions)
        self.last_best = 0

    def select(self, active: np.ndarray, x: np.ndarray) -> int:
        self.last_model = self.exp3.draw()  # Alg. 2: draw model m ~ EXP3
        scores = self.bank.predict(np.full(self.n_actions, self.last_model, dtype=np.int64), active)
        self.last_best = int(np.argmax(scores))  # k_hat_t of the acting model
        self.last_probs = explore_probs(scores, self.gamma)  # P_t(k) of the acting model
        return sample_index(self.last_probs, self.rng)

    def update(self, active: np.ndarray, x: np.ndarray, action: int, reward: float) -> None:
        # Eq. (1) / Theorem 1: update only the predicted arm k_hat_t (REPRODUCTION N12), in every
        # model's net, with weight 1/P of the acting model (B2-3).
        update_predicted_arm(self.bank, active, action, self.last_best, reward, self.last_probs)
        self.exp3.update(self.last_model, reward)  # Eq. (3)
