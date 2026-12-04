import numpy as np

from algorithms.neuralbandit1 import NeuralBandit1
from algorithms.exp3 import EXP3

# model_probability: probability of selecting an NB1 configuration, used for EXP3 update
# arm_probability: probability of selecting an LLM given that configuration, used for neural network update
class NeuralBandit2:
    """
    NeuralBandit2 implementation based on
    Algorithm 2 of the original paper.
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

        self.configurations = configurations
        self.n_models = len(configurations)
        self.n_arms = n_arms

        # Independent random seeds
        seeds = np.random.SeedSequence(seed).spawn(
            self.n_models + 1
        )

        # Initialize one NB1 per configuration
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

        # EXP3 selects among NB1 configurations
        self.exp3 = EXP3(
            n_models=self.n_models,
            gamma_model=gamma_model,
            seed=int(seeds[-1].generate_state(1)[0])
        )

        self.model_counts = np.zeros(
            self.n_models, dtype=int
        )

        self.pending_decision = None

    def select_arm(self, context):

        if self.pending_decision is not None:
            raise RuntimeError(
                "Update previous decision first"
            )

        # EXP3 selects a configuration
        model_index, model_probability = (
            self.exp3.select_model()
        )

        # Selected NB1 chooses an arm
        arm, arm_probability = (
            self.models[model_index].select_arm(context)
        )

        self.model_counts[model_index] += 1

        self.pending_decision = (
            model_index,
            model_probability,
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
            model_index,
            model_probability,
            selected_arm,
            arm_probability
        ) = self.pending_decision

        if arm != selected_arm:
            raise ValueError("Incorrect selected arm")

        if not np.isclose(probability, arm_probability):
            raise ValueError("Incorrect arm probability")

        if reward not in (0, 1):
            raise ValueError("Invalid reward")

        # Every configuration learns from
        # the observed arm's reward
        losses = []

        for model in self.models:

            loss = model.update(
                context,
                arm,
                reward,
                arm_probability
            )

            losses.append(loss)

        # Update EXP3 for the selected configuration
        self.exp3.update(
            model_index,
            reward,
            model_probability
        )

        self.pending_decision = None

        return float(np.mean(losses))

    def model_probabilities(self):

        return self.exp3.probabilities()
