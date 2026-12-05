import numpy as np


class EXP3:
    def __init__(self, n_models, gamma_model=0.1, seed=710):
        self.n_models = n_models
        self.gamma_model = gamma_model

        if n_models < 1:
            raise ValueError("n_models must be positive.")

        if not 0 < gamma_model <= 1:
            raise ValueError("gamma_model must be in (0, 1].")

        # Initialize all model weights to 1
        self.log_weights = np.zeros(n_models, dtype=float)

        # Random number generator
        self.rng = np.random.default_rng(seed)

    @property
    def weights(self):
        # Relative weights, normalized for numerical stability
        return np.exp(self.log_weights - np.max(self.log_weights))

    def get_probabilities(self):
        # Equation (2): EXP3 model-selection probabilities
        normalized_weights = self.weights / self.weights.sum()

        probabilities = (
            (1 - self.gamma_model) * normalized_weights
            + self.gamma_model / self.n_models
        )

        return probabilities

    def select_model(self):
        probabilities = self.get_probabilities()

        model_idx = self.rng.choice(
            self.n_models,
            p=probabilities
        )

        return int(model_idx), float(probabilities[model_idx])

    def update(self, model_idx, reward, probability):
        # Equation (3): EXP3 weight update
        if not 0 <= model_idx < self.n_models:
            raise ValueError("Invalid model index.")

        if not 0 <= reward <= 1:
            raise ValueError("Reward must be between 0 and 1.")

        if not 0 < probability <= 1:
            raise ValueError("Invalid selection probability.")

        self.log_weights[model_idx] += (
            self.gamma_model * reward
            / (self.n_models * probability)
        )
