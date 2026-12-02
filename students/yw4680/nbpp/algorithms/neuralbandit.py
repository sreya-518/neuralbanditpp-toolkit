"""NeuralBandit1/2/3 (Allesiardo, Feraud & Bouneffouf, 2014), following
Algorithms 1-3 of the paper.

Shared ingredients: one sigmoid MLP per (arm, model), quadratic loss,
epsilon-greedy exploration with a constant ``gamma`` and the importance-
weighted update of Eq. (1), Delta = lr * x * delta * 1[k = k_t] / P_t(k).
"""
from __future__ import annotations

import numpy as np

from ..exploration.exp3 import Exp3Bank
from ..models.committee import MLPCommittee

# The 15 models of Sec. 5: hidden sizes x learning rates.
PAPER_GRID = [(h, lr) for h in (1, 5, 25, 50, 100) for lr in (0.01, 0.1, 1.0)]


class _NeuralBanditBase:
    name = "NeuralBandit"

    def __init__(self, d, n_arms, grid, gamma, ipw, ipw_clip, sparse, loss, seed):
        self.rng = np.random.default_rng(seed)
        self.gamma, self.ipw, self.ipw_clip = gamma, ipw, ipw_clip
        hs, lrs = zip(*grid)
        self.net = MLPCommittee(d, n_arms, hs, lrs, self.rng, sparse=sparse, loss=loss)

    @property
    def n_arms(self):
        return self.net.K

    def add_arm(self):
        self.net.add_arm()

    def _epsilon_greedy(self, greedy):
        """Play ``greedy`` w.p. 1 - gamma, otherwise a uniform arm."""
        if self.rng.random() < self.gamma:
            return int(self.rng.integers(self.n_arms))
        return int(greedy)

    def _weight(self, prob):
        if not self.ipw:
            return 1.0
        w = 1.0 / prob
        return min(w, self.ipw_clip) if self.ipw_clip else w

    def _noise(self, shape):
        return 1e-12 * self.rng.random(shape)   # random tie-breaking


class NeuralBandit1(_NeuralBanditBase):
    """Algorithm 1: a single model, epsilon-greedy, importance-weighted SGD."""
    name = "NeuralBandit1"

    def __init__(self, d, n_arms, hidden=50, lr=0.1, gamma=0.005, ipw=True,
                 ipw_clip=None, sparse=False, loss="mse", seed=0):
        super().__init__(d, n_arms, [(hidden, lr)], gamma, ipw, ipw_clip, sparse, loss, seed)

    def select(self, x):
        out = self.net.forward(x)[:, 0]
        greedy = int(np.argmax(out + self._noise(out.shape)))
        k = self._epsilon_greedy(greedy)
        self._prob = self.gamma / self.n_arms + (1.0 - self.gamma) * (k == greedy)
        return k

    def update(self, x, k, r):
        self.net.backward(x, k, r, self.net.lrs * self._weight(self._prob))


class NeuralBandit2(_NeuralBanditBase):
    """Algorithm 2: M models, one EXP3 picks the model that acts each round.

    Every model updates its network of the played arm.  The importance weight
    uses the propensity of the played arm under the whole NeuralBandit2 policy
    (the EXP3 mixture of the models' epsilon-greedy rules), which keeps the
    update unbiased for all models, not only the one that acted.
    """
    name = "NeuralBandit2"

    def __init__(self, d, n_arms, grid=PAPER_GRID, gamma=0.005, gamma_model=0.1,
                 ipw=True, ipw_clip=None, sparse=False, loss="mse", seed=0):
        super().__init__(d, n_arms, grid, gamma, ipw, ipw_clip, sparse, loss, seed)
        self.exp3 = Exp3Bank(1, len(grid), gamma_model, self.rng)

    def select(self, x):
        out = self.net.forward(x)                              # (K, M)
        greedy = np.argmax(out + self._noise(out.shape), axis=0)
        m = self.exp3.draw()
        k = self._epsilon_greedy(greedy[m[0]])
        pm = self.exp3._p[0]
        self._prob = self.gamma / self.n_arms + (1.0 - self.gamma) * pm[greedy == k].sum()
        self._m = m
        return k

    def update(self, x, k, r):
        self.net.backward(x, k, r, self.net.lrs * self._weight(self._prob))
        self.exp3.update(self._m, r)


class NeuralBandit3(_NeuralBanditBase):
    """Algorithm 3: one EXP3 per arm chooses which model scores that arm."""
    name = "NeuralBandit3"

    def __init__(self, d, n_arms, grid=PAPER_GRID, gamma=0.005, gamma_model=0.1,
                 ipw=True, ipw_clip=None, sparse=False, loss="mse", seed=0,
                 discount=1.0):
        super().__init__(d, n_arms, grid, gamma, ipw, ipw_clip, sparse, loss, seed)
        self.exp3 = Exp3Bank(n_arms, len(grid), gamma_model, self.rng, discount)

    def add_arm(self):
        super().add_arm()
        self.exp3.add_row()

    def select(self, x):
        out = self.net.forward(x)                              # (K, M)
        ms = self.exp3.draw()                                  # model per arm
        scores = out[np.arange(self.n_arms), ms]
        greedy = int(np.argmax(scores + self._noise(scores.shape)))
        k = self._epsilon_greedy(greedy)
        self._prob = self.gamma / self.n_arms + (1.0 - self.gamma) * (k == greedy)
        self._ms = ms
        return k

    def update(self, x, k, r):
        self.net.backward(x, k, r, self.net.lrs * self._weight(self._prob))
        self.exp3.update(self._ms, r)
