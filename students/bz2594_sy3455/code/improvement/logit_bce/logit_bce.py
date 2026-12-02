"""NeuralBandit2 and NeuralBandit3 whose MLPs have a logit output trained with binary cross-entropy (issue #3).

In the paper (reproduce/bandits.py) each MLP has a sigmoid output o = sigmoid(z) trained on the quadratic loss
(r - o)^2 / 2, whose gradient with respect to z is (o - r) o (1 - o). The factor o (1 - o) is close to 0 when o is
close to 0 or 1, so a network that is confident but wrong learns very slowly. Here the MLP outputs the logit z and
is trained on the binary cross-entropy -r log sigmoid(z) - (1 - r) log(1 - sigmoid(z)), whose gradient with respect
to z is sigmoid(z) - r: the factor is gone.

Everything else follows reproduce/bandits.py: sigmoid hidden layer, no biases, weights from U(-0.5, 0.5) drawn in
the same order (so a seed gives the same initial weights and start position as reproduce/run.py), SGD with the
model's lambda, no 1/P weight, and the same EXP3 committees. Actions are ranked by their logits, which ranks them
as sigmoid(z) does, so the gamma-greedy exploration is unchanged.
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(REPO, "reproduce"))
import bandits  # noqa: E402  (reproduce/bandits.py)
from bandits import EXP3, MODELS, sigmoid  # noqa: E402


class LogitCommittee(bandits.Committee):
    """bandits.Committee with a logit output: forward returns z instead of sigmoid(z), update minimises the
    binary cross-entropy instead of the quadratic loss. Architecture and initialisation are inherited unchanged."""

    def forward(self, x):
        """Logits of all networks, shape (K, M)."""
        self.h = sigmoid(self.W1[x].sum(0))  # (K, S)
        self.z = np.add.reduceat(self.h * self.v, self.start, axis=1)
        return self.z

    def update(self, x, k, r, weight):
        """One backprop step on the binary cross-entropy of sigmoid(z) and r for action k's network in every model,
        scaled by weight. Its gradient with respect to z is sigmoid(z) - r, without the o (1 - o) factor."""
        h = self.h[k]
        d_out = (r - sigmoid(self.z[k]))[self.unit_model]  # output delta, repeated for each hidden unit
        d_hid = d_out * self.v[k] * h * (1 - h)
        step = self.unit_lr * weight
        self.v[k] += step * d_out * h
        self.W1[x, k] += step * d_hid


class LogitNeuralBandit(bandits.NeuralBandit):
    """bandits.NeuralBandit (NB2 if per_action=False, NB3 if per_action=True) built on LogitCommittee."""

    def __init__(self, K, D, rng, per_action, gamma=0.005, gamma_model=0.1):
        self.K, self.rng, self.gamma = K, rng, gamma
        self.net = LogitCommittee(K, D, rng)
        self.exp3 = EXP3(K if per_action else 1, len(MODELS), gamma_model, rng)
