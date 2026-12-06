"""Exploration: EXP3 for choosing committee members (Eqs. 2-3) and gamma-greedy action probabilities."""
import numpy as np


class EXP3:
    def __init__(self, n_models, gamma=0.1, seed=42):
        if n_models < 1:
            raise ValueError("n_models must be positive.")
        if not 0 < gamma <= 1:
            raise ValueError("gamma must be in (0, 1].")

        self.n_models = n_models
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

        # log(1) = 0: all models start with equal weights.
        self.log_weights = np.zeros(n_models, dtype=np.float64)

    def probabilities(self):
        # Stable normalization avoids exponential overflow.
        shifted = self.log_weights - self.log_weights.max()
        weights = np.exp(shifted)
        normalized_weights = weights / weights.sum()

        return (
            (1.0 - self.gamma) * normalized_weights
            + self.gamma / self.n_models
        )

    def select_model(self):
        probabilities = self.probabilities()

        model_index = int(
            self.rng.choice(self.n_models, p=probabilities)
        )

        return model_index, float(probabilities[model_index])

    def update(self, model_index, reward, model_probability):
        if not 0 <= model_index < self.n_models:
            raise ValueError("Invalid model index.")
        if not 0 <= reward <= 1:
            raise ValueError("Reward must be in [0, 1].")
        if not 0 < model_probability <= 1:
            raise ValueError("Model probability must be in (0, 1].")

        estimated_reward = reward / model_probability

        self.log_weights[model_index] += (
            self.gamma * estimated_reward / self.n_models
        )

        # Subtracting a common constant preserves relative weights.
        self.log_weights -= self.log_weights.max()


def exploration_probabilities(greedy_action, n_actions, gamma):
    """P_t(k) = (1 - gamma) * 1[k = greedy] + gamma / K  (the paper's gamma-greedy exploration)."""
    probabilities = np.full(n_actions, gamma / n_actions)
    probabilities[greedy_action] += 1.0 - gamma
    return probabilities
