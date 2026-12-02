"""NeuralBandit2 (Allesiardo et al. 2014, Algorithm 2).

One EXP3 over M NB1 models. The sampled model chooses the action with its own
epsilon-greedy rule. After the reward, the played-arm network of every model is
updated, then EXP3 is updated for the sampled model with the same reward.
"""

from __future__ import annotations

import numpy as np

from .committee import Committee
from .exp3 import sample_one


class NeuralBandit2(Committee):
    def arm_probs(self, x: np.ndarray) -> np.ndarray:
        """Marginal probability of each arm: sum_m P(m) P_m(k)."""
        pm = self.model_probs(self.bank.forward(x))
        return self.exp3.probs()[0] @ pm

    def select(self, x):
        pm = self.model_probs(self.bank.forward(x))  # (M, K)
        p_exp3 = self.exp3.probs()[0]  # (M,)
        m = sample_one(p_exp3, self.rng)
        arm = sample_one(pm[m], self.rng)
        prob = float(p_exp3 @ pm[:, arm])  # true probability the committee plays `arm`
        self._last = (m, float(p_exp3[m]), pm)
        return arm, prob

    def update(self, x, arm, reward, prob):
        m, p_m, pm = self._last
        self._bank_update(x, arm, reward, pm, prob)
        self.exp3.update(0, m, reward, p_m)
