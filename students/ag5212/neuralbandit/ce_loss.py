"""NeuralBandit1 trained with cross-entropy instead of squared error (drift fix).

Identical to bandit.NeuralBandit1 except for one line of train():
    squared error:  d_out = (reward - o) * o * (1 - o)
    cross-entropy:  d_out = (reward - o)
With a sigmoid output, the o(1 - o) factor is ~0 when o is near 0 or 1, so under
squared error a network pushed to ~0 can no longer learn ("dead"). Under
cross-entropy a dead network that wins gets a step of size ~lr, so it can recover.

The update rule (when to train, the 1/P weight) is NB1's own update() (rule A);
with gamma = 0 it is the same as rule E. bandit.py is not changed.
"""
import numpy as np
from .bandit import NeuralBandit1


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class NeuralBandit1CE(NeuralBandit1):
    def train(self, x, action, reward, p):
        h = sigmoid(self.W1[action] @ x)
        o = sigmoid(self.W2[action] @ h)
        d_out = reward - o                                   # cross-entropy: no o(1 - o)
        d_hid = d_out * self.W2[action] * h * (1 - h)
        step = self.lr / p
        self.W2[action] += step * d_out * h
        self.W1[action] += step * np.outer(d_hid, x)