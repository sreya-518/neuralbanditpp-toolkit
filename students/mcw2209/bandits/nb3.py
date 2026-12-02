"""NeuralBandit3 (Allesiardo et al. 2014, Algorithm 3).

One EXP3 per arm. For each arm k a model m_k is drawn from arm k's EXP3, and arm k
is scored by model m_k's network. Epsilon-greedy over these scores picks the arm.
After the reward, the played-arm network of every model is updated, and the EXP3
of the played arm is updated for its sampled model.

The `prob` returned by select() is P(arm | sampled models). The marginal over the
model draws has no closed form that is cheap to compute.
"""

from __future__ import annotations

import numpy as np

from .base import epsilon_greedy_probs
from .committee import Committee
from .exp3 import sample_one


class NeuralBandit3(Committee):
    def exp3_instances(self, n_arms: int) -> int:
        return n_arms

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        # cumulative counts for diagnosing per-arm EXP3 behaviour (docs/assumptions.md, NB3 finding)
        self.n_sampled = np.zeros((self.K, self.M), dtype=np.int64)  # model m drawn for arm k
        self.n_played = np.zeros((self.K, self.M), dtype=np.int64)  # ... and arm k was played
        self.n_correct = np.zeros((self.K, self.M), dtype=np.int64)  # ... and it was correct

    def snapshot_arrays(self) -> dict:
        return {"nb3_sampled": self.n_sampled.copy(), "nb3_played": self.n_played.copy(),
                "nb3_correct": self.n_correct.copy()}

    def select(self, x):
        scores = self.bank.forward(x)  # (M, K)
        p_exp3 = self.exp3.probs()  # (K, M)
        models = self.exp3.sample(self.rng, p_exp3)  # (K,) model per arm
        s = scores[models, np.arange(self.K)]
        p, _ = epsilon_greedy_probs(s, self.gamma)
        arm = sample_one(p, self.rng)
        self._last = (models, p_exp3, scores)
        return arm, float(p[arm])

    def update(self, x, arm, reward, prob):
        models, p_exp3, scores = self._last
        self._bank_update(x, arm, reward, self.model_probs(scores), prob)
        m = int(models[arm])
        self.exp3.update(arm, m, reward, float(p_exp3[arm, m]))
        self.n_sampled[np.arange(self.K), models] += 1
        self.n_played[arm, m] += 1
        self.n_correct[arm, m] += int(reward)
