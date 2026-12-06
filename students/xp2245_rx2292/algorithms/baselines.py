"""Baselines from the paper's Figure 1: Banditron, LinUCB and Contextual Thompson Sampling (CTS)."""
import numpy as np


class Banditron:
    """Banditron (Kakade, Shalev-Shwartz & Tewari, 2008): one linear perceptron per action,
    gamma-greedy exploration and an unbiased perceptron update from bandit feedback."""

    def __init__(self, input_dim=94, n_actions=7, gamma=0.005, seed=42):
        self.W = np.zeros((n_actions, input_dim))
        self.n_actions, self.gamma = n_actions, gamma
        self.rng = np.random.default_rng(seed)

    def select_action(self, context):
        greedy_action = int(np.argmax(self.W @ context))
        probabilities = np.full(self.n_actions, self.gamma / self.n_actions)
        probabilities[greedy_action] += 1.0 - self.gamma
        action = int(self.rng.choice(self.n_actions, p=probabilities))
        return action, {"greedy_action": greedy_action, "action_probability": float(probabilities[action])}

    def update(self, context, action, reward, info):
        # U = x * (1[correct] * 1[r = played] / P(played) - 1[r = greedy])
        if reward > 0:
            self.W[action] += context / info["action_probability"]
        self.W[info["greedy_action"]] -= context


class LinearBandit:
    """Disjoint linear models (one ridge regression per action), shared by LinUCB and CTS.
    For each action k: A_k = I + sum x x^T, b_k = sum r x, theta_k = A_k^{-1} b_k.
    A_k^{-1} is kept up to date with the Sherman-Morrison formula."""

    def __init__(self, input_dim=94, n_actions=7, seed=42):
        self.A_inv = np.tile(np.eye(input_dim), (n_actions, 1, 1))
        self.b = np.zeros((n_actions, input_dim))
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def _mean_and_variance(self, context):
        idx = np.flatnonzero(context)
        val = context[idx].astype(np.float64)
        A_inv_x = self.A_inv[:, :, idx] @ val                       # (K, d)
        mean = np.einsum("kd,kd->k", self.b, A_inv_x)               # theta_k . x
        variance = A_inv_x[:, idx] @ val                            # x^T A_k^{-1} x
        return mean, variance

    def update(self, context, action, reward, info):
        idx = np.flatnonzero(context)
        val = context[idx].astype(np.float64)
        A_inv_x = self.A_inv[action][:, idx] @ val
        self.A_inv[action] -= np.outer(A_inv_x, A_inv_x) / (1.0 + A_inv_x[idx] @ val)
        self.b[action, idx] += reward * val


class LinUCB(LinearBandit):
    """LinUCB with disjoint linear models (Li et al., 2010): play argmax_k theta_k.x + alpha * sqrt(x^T A_k^{-1} x)."""

    def __init__(self, alpha=1.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha

    def select_action(self, context):
        mean, variance = self._mean_and_variance(context)
        return int(np.argmax(mean + self.alpha * np.sqrt(variance))), {}


class ContextualThompsonSampling(LinearBandit):
    """Thompson sampling with linear payoffs (Agrawal & Goyal, 2012), one model per action:
    sample theta_k ~ N(theta_k_hat, v^2 A_k^{-1}) and play argmax_k theta_k . x.
    Only the scores theta_k . x matter, so each score is sampled directly from its
    distribution N(theta_k_hat . x, v^2 x^T A_k^{-1} x), which is equivalent."""

    def __init__(self, v=0.1, **kwargs):
        super().__init__(**kwargs)
        self.v = v

    def select_action(self, context):
        mean, variance = self._mean_and_variance(context)
        return int(np.argmax(mean + self.v * np.sqrt(variance) * self.rng.standard_normal(self.n_actions))), {}
