"""NeuralBandit1 with fan-in scaled initial weights (capacity ablation).

Identical to bandit.NeuralBandit1 except for the starting weights:
    W1 ~ uniform(-1/sqrt(n_features), 1/sqrt(n_features))   instead of uniform(-0.5, 0.5)
    W2 ~ uniform(-1/sqrt(n_hidden),   1/sqrt(n_hidden))     instead of uniform(-0.5, 0.5)

Why: with uniform(-0.5, 0.5), no biases and sigmoid units, the output's weighted
sum grows with the number of hidden units, so a 1,000-unit network starts with
its output sigmoid saturated (near 0 or 1) and cannot learn. Scaling by fan-in
keeps the starting output near 0.5 at any width, which makes the wide network a
fair capacity comparison for the 10 x 100-unit ensemble.

bandit.py is not changed.
"""
import numpy as np
from .bandit import NeuralBandit1


class NeuralBandit1Scaled(NeuralBandit1):
    def __init__(self, n_actions, n_features, n_hidden, lr, gamma, seed):
        super().__init__(n_actions, n_features, n_hidden, lr, gamma, seed)
        b1 = 1.0 / np.sqrt(n_features)
        b2 = 1.0 / np.sqrt(n_hidden)
        self.W1 = self.rng.uniform(-b1, b1, (n_actions, n_hidden, n_features))
        self.W2 = self.rng.uniform(-b2, b2, (n_actions, n_hidden))