import numpy as np

from algorithms.neuralbandit1 import NeuralBandit1
from algorithms.exp3 import EXP3


class NeuralBandit3:
    """
    NeuralBandit3 based on Algorithm 3
    of the original paper.
    """

    def __init__(
        self,
        input_dim=384,
        n_arms=3,
        gamma=0.005,
        gamma_model=0.1,
        configurations=None,
        seed=42,
        importance_clip=5.0
    ):

        if configurations is None:
            configurations = [
                (hidden_dim, learning_rate)
                for hidden_dim in [1, 5, 25, 50, 100]
                for learning_rate in [0.01, 0.1, 1.0]
            ]

        if not configurations:
            raise ValueError("Configurations cannot be empty")

        if n_arms < 1:
            raise ValueError("At least one arm is required")

        self.configurations = configurations
        self.n_models = len(configurations)
        self.n_arms = n_arms
        self.gamma = gamma

        self.rng = np.random.default_rng(seed)

        seeds = np.random.SeedSequence(seed).spawn(
            self.n_models + self.n_arms
        )

        # Create one NB1 instance per configuration.
        self.models = []

        for i, (hidden_dim, lr) in enumerate(
            configurations
        ):

            model = NeuralBandit1(
                input_dim=input_dim,
                n_arms=n_arms,
                hidden_dim=hidden_dim,
                gamma=gamma,
                learning_rate=lr,
                seed=int(seeds[i].generate_state(1)[0]),
                importance_clip=importance_clip
            )

            self.models.append(model)

        # Create an independent EXP3 for each arm.
        self.exp3_models = [
            EXP3(
                n_models=self.n_models,
                gamma_model=gamma_model,
                seed=int(
                    seeds[self.n_models + arm]
                    .generate_state(1)[0]
                )
            )
            for arm in range(self.n_arms)
        ]

        self.model_counts = np.zeros(
            (self.n_arms, self.n_models),
            dtype=int
        )

        self.pending_decision = None

    def select_arm(self, context):

        if self.pending_decision is not None:
            raise RuntimeError(
                "Update previous decision first"
            )

        scores = np.zeros(self.n_arms)

        selected_models = []
        model_probabilities = []

        # Each arm independently selects a configuration.
        for arm in range(self.n_arms):

            model_index, model_probability = (
                self.exp3_models[arm].select_model()
            )

            selected_models.append(model_index)
            model_probabilities.append(model_probability)

            self.model_counts[arm, model_index] += 1

            # Obtain the predicted reward for this arm.
            predictions = self.models[model_index].predict(
                context
            )

            scores[arm] = predictions[arm]

        # Identify the arm with the highest predicted reward.
        best_arm = int(np.argmax(scores))

        # Balance exploration and exploitation.
        probabilities = np.full(
            self.n_arms,
            self.gamma / self.n_arms
        )

        probabilities[best_arm] += 1 - self.gamma

        arm = int(
            self.rng.choice(
                self.n_arms,
                p=probabilities
            )
        )

        arm_probability = float(probabilities[arm])

        self.pending_decision = (
            selected_models,
            model_probabilities,
            arm,
            arm_probability
        )

        return arm, arm_probability

    def update(
        self,
        context,
        arm,
        reward,
        probability
    ):

        if self.pending_decision is None:
            raise RuntimeError(
                "Select an arm before updating"
            )

        (
            selected_models,
            model_probabilities,
            selected_arm,
            arm_probability
        ) = self.pending_decision

        if arm != selected_arm:
            raise ValueError("Incorrect selected arm")

        if not np.isclose(probability, arm_probability):
            raise ValueError("Incorrect arm probability")

        if reward not in (0, 1):
            raise ValueError("Invalid reward")

        losses = []

        # Train every configuration for the observed arm.
        for model in self.models:

            loss = model.update(
                context,
                arm,
                reward,
                arm_probability
            )

            losses.append(loss)

        # Update each EXP3 using the overall routing reward.
        for k in range(self.n_arms):

            self.exp3_models[k].update(
                selected_models[k],
                reward,
                model_probabilities[k]
            )

        self.pending_decision = None

        return float(np.mean(losses))

    def model_probabilities(self):

        return np.array([
            exp3.probabilities()
            for exp3 in self.exp3_models
        ])
