"""EXP3 (Auer et al., 2002), the model selector of NeuralBandit2/3, with an
optional exponential discount used by NeuralBandit++."""
from __future__ import annotations

import numpy as np


class Exp3Bank:
    """``rows`` independent EXP3 instances over the same ``n`` experts.

    ``discount`` < 1 multiplies the log-weights by ``discount`` before every
    update (w <- w ** discount), so evidence older than roughly
    1 / (1 - discount) rounds fades and the selector can move to another
    expert after a drift.  ``discount`` = 1 is the original EXP3.
    """

    def __init__(self, rows, n, gamma, rng, discount=1.0):
        self.n, self.gamma, self.discount, self.rng = n, gamma, discount, rng
        self.logw = np.zeros((rows, n))
        self._p = None

    def add_row(self):
        self.logw = np.vstack([self.logw, np.zeros((1, self.n))])

    def probs(self):
        w = np.exp(self.logw - self.logw.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        return (1.0 - self.gamma) * w + self.gamma / self.n

    def draw(self):
        """Draw one expert per row and remember the probabilities for ``update``."""
        p = self.probs()
        c = p.cumsum(axis=1)
        u = self.rng.random(len(p))[:, None] * c[:, -1:]
        self._p = p
        return np.minimum((c < u).sum(axis=1), self.n - 1)

    def update(self, choice, reward):
        """Importance-weighted EXP3 update of every row's chosen expert (Eq. 3)."""
        rows = np.arange(len(self.logw))
        if self.discount < 1.0:
            self.logw *= self.discount
        self.logw[rows, choice] += self.gamma * reward / (self._p[rows, choice] * self.n)
