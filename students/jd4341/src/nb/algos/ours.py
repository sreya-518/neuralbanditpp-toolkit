"""Our extension of NB3-clip.

C1 is selected-arm full-information committee weighting: when an arm is played, every committee
member's prediction for that arm is scored. It is not full-information feedback across actions;
unplayed arms still reveal nothing.
"""
import numpy as np

from nb.algos.neuralbandit import NB3


class FixedShareHedge:
    """`n_instances` independent Fixed-Share Hedge distributions over `n_experts` (Herbster & Warmuth, 1998)."""

    def __init__(self, n_instances, n_experts, eta, alpha):
        self.p = np.full((n_instances, n_experts), 1.0 / n_experts)
        self.eta = eta
        self.alpha = alpha

    def probs(self):
        return self.p

    def update(self, instance, losses):
        """Exponential update on `losses` in [0, 1], then share alpha of the mass uniformly."""
        p = self.p[instance] * np.exp(-self.eta * losses)
        self.p[instance] = (1 - self.alpha) * p / p.sum() + self.alpha / len(p)


class NB3C1(NB3):
    """`NB3-clip+C1`: NB3-clip with each arm's EXP3 replaced by Fixed-Share Hedge over the M models."""

    def update_weighting(self, arm, reward):
        """Score every model on the played arm with its prediction made before this round's update."""
        self.weighting.update(arm, (reward - self.net.out[arm]) ** 2)
