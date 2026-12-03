"""neuralbandit1 and neuralbandit2 (allesiardo, feraud, bouneffouf 2014, algorithms 1 and 2).

neuralbandit2 = the same 15-model committee as neuralbandit3, but ONE exp3 over the models
instead of one per action: each round a single model is drawn, that model alone scores every
action and picks one (with the gamma exploration of neuralbandit1), every model's network for
the played action is updated, and only the drawn model's exp3 weight is credited.

neuralbandit1 = one model, no model selection. it is neuralbandit2 with a committee of one.

the update is the unweighted one, the same pinned choice as nb3 (see nb3.py for why).
"""
from itertools import product

import numpy as np

from nbpp.algorithms.base import Policy
from nbpp.models.committee import Committee
from nbpp.nonstationary import exp3


class NeuralBandit2(Policy):
    def __init__(self, n_features, n_actions, seed=0, hidden=(1, 5, 25, 50, 100), lrs=(0.01, 0.1, 1.0),
                 gamma=0.005, gamma_model=0.1, importance_weighted=False):
        super().__init__(n_features, n_actions, seed)
        grid = list(product(hidden, lrs))
        self.net = Committee(n_features, n_actions, [h for h, _ in grid], [l for _, l in grid], self.rng)
        self.M = len(grid)
        self.gamma, self.gamma_model = gamma, gamma_model
        self.logw = np.zeros((1, self.M))  # one exp3 for the whole committee
        self.importance_weighted = importance_weighted

    def act(self, context):
        nz = np.flatnonzero(context)
        vals = context[nz].astype(np.float64)
        p_model = exp3.probs(self.logw, self.gamma_model)
        drawn = exp3.draw(p_model, self.rng)
        # the drawn model scores all k actions with its own k networks
        scores = self.net.score_drawn(nz, vals, np.full(self.n_actions, drawn[0]))
        greedy = int(np.argmax(scores))
        a = int(self.rng.integers(self.n_actions)) if self.rng.random() < self.gamma else greedy
        p_a = (1 - self.gamma) * (a == greedy) + self.gamma / self.n_actions
        self._last = (nz, vals, p_model, drawn, p_a)
        return a

    def update(self, context, action, reward):
        nz, vals, p_model, drawn, p_a = self._last
        self.net.update_action(nz, vals, action, reward, 1.0 / p_a if self.importance_weighted else 1.0)
        exp3.update(self.logw, drawn, p_model, reward, self.gamma_model)

    def cost(self):
        return {"nets_evaluated": self.n_actions + self.M, "nets_updated": self.M, "params": self.net.n_params()}


class NeuralBandit1(NeuralBandit2):
    """one network per action with a fixed hidden size and learning rate."""

    def __init__(self, n_features, n_actions, seed=0, hidden=25, lr=0.1, gamma=0.005, importance_weighted=False):
        super().__init__(n_features, n_actions, seed, hidden=(hidden,), lrs=(lr,), gamma=gamma,
                         importance_weighted=importance_weighted)
