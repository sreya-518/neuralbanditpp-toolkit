"""linucb with disjoint linear models (li et al. 2010), the classical baseline."""
import numpy as np

from nbpp.algorithms.base import Policy


class LinUCB(Policy):
    def __init__(self, n_features, n_actions, seed=0, alpha=1.0):
        super().__init__(n_features, n_actions, seed)
        self.alpha = alpha
        d = n_features + 1  # constant feature for the intercept
        self.Ainv = np.stack([np.eye(d)] * n_actions)
        self.b = np.zeros((n_actions, d))
        self.theta = np.zeros((n_actions, d))

    def _x(self, context):
        return np.append(context, 1.0).astype(np.float64)

    def act(self, context):
        x = self._x(context)
        Ax = self.Ainv @ x  # (K, d)
        ucb = self.theta @ x + self.alpha * np.sqrt(np.maximum(Ax @ x, 0.0))
        return int(self.rng.choice(np.flatnonzero(ucb >= ucb.max() - 1e-12)))

    def update(self, context, action, reward):
        x = self._x(context)
        Ax = self.Ainv[action] @ x
        # sherman-morrison: the inverse after adding x x^T, without inverting anything
        self.Ainv[action] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[action] += reward * x
        self.theta[action] = self.Ainv[action] @ self.b[action]

    def cost(self):
        return {"nets_evaluated": 0, "nets_updated": 0, "params": int(self.theta.size)}
