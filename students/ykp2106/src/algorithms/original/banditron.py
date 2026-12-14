"""Banditron (Kakade, Shalev-Shwartz & Tewari, ICML 2008, Algorithm 1) -- REPRODUCTION BL6."""
import numpy as np

from .common import explore_probs, sample_index


class Banditron:
    """Multiclass linear bandit learner; reward is 1[played action = true label]."""

    def __init__(self, dim: int, n_actions: int, gamma: float, rng: np.random.Generator) -> None:
        self.K = n_actions
        self.gamma = gamma
        self.rng = rng
        self.W = np.zeros((n_actions, dim))  # W_1 = 0
        self.last_best = 0
        self.last_probs = np.full(n_actions, 1.0 / n_actions)

    def select(self, active: np.ndarray, x: np.ndarray) -> int:
        scores = self.W @ x
        self.last_best = int(np.argmax(scores))                 # y_hat = argmax_k (W x)_k
        self.last_probs = explore_probs(scores, self.gamma)     # P(k) = (1-g)1[k=y_hat] + g/K
        return sample_index(self.last_probs, self.rng)          # y_tilde ~ P

    def update(self, active: np.ndarray, x: np.ndarray, action: int, reward: float) -> None:
        """W += x (x) (1[y = y_tilde] e_{y_tilde} / P(y_tilde) - e_{y_hat})."""
        if reward > 0.0:  # reward = 1[y = y_tilde]
            self.W[action] += x / self.last_probs[action]
        self.W[self.last_best] -= x
