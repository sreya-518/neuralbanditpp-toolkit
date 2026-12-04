import numpy as np

# Learns which configuration to favor based on feedback

class EXP3:
    """
    EXP3 model selection algorithm.

    Based on equations (2) and (3) of
    A Neural Networks Committee for the
    Contextual Bandit Problem.
    """

    def __init__(
        self,
        n_models,
        gamma_model=0.1,
        seed=42
    ):

        if n_models < 1:
            raise ValueError("At least one model is required")

        if not 0 < gamma_model <= 0.5:
            raise ValueError("Invalid exploration rate")

        self.n_models = n_models
        self.gamma_model = gamma_model

        self.rng = np.random.default_rng(seed)

        # log(1) = 0, equivalent to initializing
        # every original EXP3 weight to 1
        self.log_weights = np.zeros(
            n_models, dtype=np.float64
        )

    def probabilities(self):
        """
        Calculate model selection probabilities.
        """

        # Numerically stable exponential weights
        weights = np.exp(
            self.log_weights - self.log_weights.max()
        )

        normalized_weights = weights / weights.sum()

        probabilities = (
            (1 - self.gamma_model)
            * normalized_weights
            + self.gamma_model / self.n_models
        )

        return probabilities

    def select_model(self):
        """
        Sample a model and return its probability.
        """

        probabilities = self.probabilities()

        model = int(
            self.rng.choice(
                self.n_models,
                p=probabilities
            )
        )

        return model, float(probabilities[model])

    def update(self, model, reward, probability):
        """
        Update the selected model's EXP3 weight.
        """

        if not 0 <= model < self.n_models:
            raise ValueError("Invalid model index")

        if not 0 <= reward <= 1:
            raise ValueError("Invalid reward")

        if not 0 < probability <= 1:
            raise ValueError("Invalid probability")

        estimated_reward = reward / probability

        self.log_weights[model] += (
            self.gamma_model
            * estimated_reward
            / self.n_models
        )

        # Keep log weights numerically stable
        self.log_weights -= self.log_weights.max()
