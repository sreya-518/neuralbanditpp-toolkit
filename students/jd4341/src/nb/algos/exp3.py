"""EXP3 (Auer et al., 2002) as in Eqs. (2)-(3) of the paper, with weights kept in log-space."""
import numpy as np


class EXP3:
    """`n_instances` independent EXP3s, each over the same `n_experts`.

    alpha > 0 adds fixed share (Herbster & Warmuth, 1998) to every update, the step that FixedShareHedge uses.
    """

    def __init__(self, n_instances, n_experts, gamma, alpha=0.0):
        self.logw = np.zeros((n_instances, n_experts))
        self.gamma = gamma
        self.alpha = alpha

    def probs(self):
        w = np.exp(self.logw - self.logw.max(axis=1, keepdims=True))
        n_experts = self.logw.shape[1]
        return (1 - self.gamma) * w / w.sum(axis=1, keepdims=True) + self.gamma / n_experts

    def update(self, instance, expert, reward, p):
        """Eq. (3): only the chosen expert's weight changes, by gamma * reward / (P(expert) * M).

        With alpha > 0, the instance's normalized weights q then become (1 - alpha) q + alpha / M.
        """
        n_experts = self.logw.shape[1]
        self.logw[instance, expert] += self.gamma * reward / (p * n_experts)
        if self.alpha:
            w = np.exp(self.logw[instance] - self.logw[instance].max())
            self.logw[instance] = np.log((1 - self.alpha) * w / w.sum() + self.alpha / n_experts)


def sample_rows(probs, rng):
    """One categorical draw per row of `probs`."""
    u = rng.random((len(probs), 1))
    return np.minimum((probs.cumsum(axis=1) < u).sum(axis=1), probs.shape[1] - 1)
