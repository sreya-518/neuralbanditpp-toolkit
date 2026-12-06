"""Update rules B and C for NeuralBandit1, 2 and 3 (paper, Section 3.6, Table 3).

Only update() changes, so networks, EXP3, choose(), seeding and run() are exactly
those of bandit.py. Rule A is bandit.py itself.

  Rule A (bandit.py):  train the played action's networks only when played = predicted,
                       step = lr / P(played)  (P is about 0.996, so the step is about lr)
  Rule B:              train on EVERY play, step = lr * min(1 / P(played), 10)
  Rule C:              train on EVERY play, step = lr

EXP3 updates are unchanged from bandit.py under every rule. In NB2 every committee
member trains with the acting model's P(played), as under rule A.
"""
import numpy as np
from .bandit import NeuralBandit1, NeuralBandit2, NeuralBandit3, sigmoid

CAP = 10


def train_capped(model, x, action, reward, p, cap=CAP):
    """NB1's squared-error step with the importance weight capped: step = lr * min(1/P, cap)."""
    h = sigmoid(model.W1[action] @ x)
    o = sigmoid(model.W2[action] @ h)
    d_out = (reward - o) * o * (1 - o)
    d_hid = d_out * model.W2[action] * h * (1 - h)
    weight = 1.0 / p if cap is None else min(1.0 / p, cap)
    step = model.lr * weight
    model.W2[action] += step * d_out * h
    model.W1[action] += step * np.outer(d_hid, x)


# ---------------------------------------------------------------- single networks
class NB1RuleB(NeuralBandit1):
    def update(self, x, action, reward):
        train_capped(self, x.astype(float), action, reward, self.p_played)


class NB1RuleC(NeuralBandit1):
    def update(self, x, action, reward):
        self.train(x.astype(float), action, reward, 1.0)


# ---------------------------------------------------------------- NeuralBandit2
class NB2RuleB(NeuralBandit2):
    def update(self, x, action, reward):
        acting = self.models[self.m]
        xf = x.astype(float)
        for model in self.models:
            train_capped(model, xf, action, reward, acting.p_played)
        self.logw[self.m] += self.gamma_model * reward / (self.pm[self.m] * self.M)


class NB2RuleC(NeuralBandit2):
    def update(self, x, action, reward):
        xf = x.astype(float)
        for model in self.models:
            model.train(xf, action, reward, 1.0)
        self.logw[self.m] += self.gamma_model * reward / (self.pm[self.m] * self.M)


# ---------------------------------------------------------------- NeuralBandit3
class NB3RuleB(NeuralBandit3):
    def update(self, x, action, reward):
        xf = x.astype(float)
        for model in self.models:
            train_capped(model, xf, action, reward, self.p_played)
        m = self.m[action]
        self.logw[action, m] += self.gamma_model * reward / (self.pm[action, m] * self.M)


class NB3RuleC(NeuralBandit3):
    def update(self, x, action, reward):
        xf = x.astype(float)
        for model in self.models:
            model.train(xf, action, reward, 1.0)
        m = self.m[action]
        self.logw[action, m] += self.gamma_model * reward / (self.pm[action, m] * self.M)


# (agent, rule) -> class; rule A is the plain class from bandit.py
RULES = {
    ('nb1', 'A'): NeuralBandit1, ('nb1', 'B'): NB1RuleB, ('nb1', 'C'): NB1RuleC,
    ('nb1', 'Ccap'): NB1RuleB,  # backwards-compatible alias for existing scripts
    ('nb2', 'A'): NeuralBandit2, ('nb2', 'B'): NB2RuleB, ('nb2', 'C'): NB2RuleC,
    ('nb2', 'Ccap'): NB2RuleB,
    ('nb3', 'A'): NeuralBandit3, ('nb3', 'B'): NB3RuleB, ('nb3', 'C'): NB3RuleC,
    ('nb3', 'Ccap'): NB3RuleB,
}
