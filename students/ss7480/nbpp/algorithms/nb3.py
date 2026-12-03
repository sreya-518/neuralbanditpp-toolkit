"""neuralbandit3 (allesiardo, feraud, bouneffouf 2014, algorithm 3) and its forgetting switches.

defaults are the paper's: 15 models = hidden {1, 5, 25, 50, 100} x learning rate {0.01, 0.1, 1},
gamma 0.005, gamma_model 0.1. with rho = 1 and reset = False this is the reproduction.

two pinned choices, both measured on the stationary stream (see README, "reproduction notes"):
  importance_weighted = False   the paper divides each step by the played action's probability.
                                on an exploration round that is a x1400 step, which saturates the
                                sigmoid outputs: after 1m rounds accuracy is 55.5%, a few points
                                above the majority-class rate. without the division nb3 reaches 77.6%
                                (the paper reports 73%).
  credit = "all"                every action's exp3 credits its drawn model with the played reward
                                ("played" = only the played action's exp3; it learns slower).

switches (the project's contribution):
  rho < 1   discounted exp3
  reset     page-hinkley on the reward stream; on alarm the exp3 weights go back to uniform and
            the worst third of each action's models is re-initialized

the two halves of the reset can be switched off one at a time, for the ablation:
  reinit_frac = 0        only the exp3 weights are reset, no network is touched
  reset_weights = False  only the networks are re-initialized, the exp3 weights are kept
"""
from itertools import product

import numpy as np

from nbpp.algorithms.base import Policy
from nbpp.models.committee import Committee
from nbpp.nonstationary import exp3
from nbpp.nonstationary.page_hinkley import PageHinkley


class NeuralBandit3(Policy):
    def __init__(self, n_features, n_actions, seed=0, hidden=(1, 5, 25, 50, 100), lrs=(0.01, 0.1, 1.0),
                 gamma=0.005, gamma_model=0.1, rho=1.0, reset=False, ph_delta=0.02, ph_threshold=50.0,
                 reinit_frac=1 / 3, reset_weights=True, importance_weighted=False, credit='all'):
        super().__init__(n_features, n_actions, seed)
        grid = list(product(hidden, lrs))
        self.net = Committee(n_features, n_actions, [h for h, _ in grid], [l for _, l in grid], self.rng)
        self.M = len(grid)
        self.gamma, self.gamma_model, self.rho = gamma, gamma_model, rho
        self.logw = np.zeros((n_actions, self.M))  # one exp3 per action
        self.detector = PageHinkley(ph_delta, ph_threshold) if reset else None
        self.n_reinit = int(self.M * reinit_frac)
        self.reset_weights = reset_weights
        self.alarms = []
        self.importance_weighted, self.credit = importance_weighted, credit
        self.t = 0

    def act(self, context):
        nz = np.flatnonzero(context)
        vals = context[nz].astype(np.float64)
        p_model = exp3.probs(self.logw, self.gamma_model)
        drawn = exp3.draw(p_model, self.rng)
        greedy = int(np.argmax(self.net.score_drawn(nz, vals, drawn)))
        a = int(self.rng.integers(self.n_actions)) if self.rng.random() < self.gamma else greedy
        p_a = (1 - self.gamma) * (a == greedy) + self.gamma / self.n_actions
        self._last = (nz, vals, p_model, drawn, p_a)
        return a

    def update(self, context, action, reward):
        nz, vals, p_model, drawn, p_a = self._last
        self.net.update_action(nz, vals, action, reward, 1.0 / p_a if self.importance_weighted else 1.0)
        # pinned choice: every action's exp3 credits its drawn model with the played reward
        if self.credit == "all":
            exp3.update(self.logw, drawn, p_model, reward, self.gamma_model, self.rho)
        else:
            row = slice(action, action + 1)
            exp3.update(self.logw[row], drawn[row], p_model[row], reward, self.gamma_model, self.rho)
        self.t += 1
        if self.detector is not None and self.detector.step(reward):
            self._forget()

    def _forget(self):
        self.alarms.append(self.t)
        for k in range(self.n_actions):
            for m in np.argsort(self.logw[k])[: self.n_reinit]:
                self.net.init_net(int(m), k)
        if self.reset_weights:
            self.logw[:] = 0.0
        self.detector.reset()

    def cost(self):
        return {"nets_evaluated": self.n_actions + self.M, "nets_updated": self.M, "params": self.net.n_params()}
