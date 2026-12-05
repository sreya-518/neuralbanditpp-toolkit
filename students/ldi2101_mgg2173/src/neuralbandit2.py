import numpy as np

from .neuralbandit1 import NeuralBandit1
from .exp3 import EXP3


class NeuralBandit2:
    """
    NeuralBandit2 (Allesiardo, Féraud and Bouneffouf, 2014), Algorithm 2.

    A committee of NeuralBandit1 models with different hidden-layer sizes
    and learning rates. At each round, EXP3 selects one model, the selected
    model chooses an action, and the network of the played action is updated
    in every model. EXP3 is then updated with the observed reward.

    Implementation choice: the importance weight used in every model's
    update is the marginal probability that NeuralBandit2 plays the observed
    action,

        P(a) = sum_m P_model(m) * P_m(a),

    which is the actual probability with which the action was generated.
    """

    def __init__(
        self,
        input_dim,
        n_actions=7,
        hidden_dims=(1, 5, 25, 50, 100),
        learning_rates=(0.01, 0.1, 1.0),
        gamma=0.005,
        gamma_model=0.1,
        seed=710
    ):
        self.n_actions = n_actions
        self.gamma = gamma

        # All combinations of hidden sizes and learning rates
        self.configurations = [
            (hidden_dim, learning_rate)
            for hidden_dim in hidden_dims
            for learning_rate in learning_rates
        ]
        self.n_models = len(self.configurations)

        # Independent random streams for every model and for EXP3
        seed_sequences = np.random.SeedSequence(seed).spawn(self.n_models + 1)

        # Initialize independent NeuralBandit1 models
        self.models = [
            NeuralBandit1(
                input_dim=input_dim,
                n_actions=n_actions,
                hidden_dim=hidden_dim,
                learning_rate=learning_rate,
                gamma=gamma,
                seed=seed_sequences[i]
            )
            for i, (hidden_dim, learning_rate)
            in enumerate(self.configurations)
        ]

        # Initialize EXP3 for model selection
        self.exp3 = EXP3(
            n_models=self.n_models,
            gamma_model=gamma_model,
            seed=seed_sequences[-1]
        )

    def get_model_action_probabilities(self, context):
        """
        Action-selection probabilities of every model, shape (M, K).
        """
        probabilities = np.full(
            (self.n_models, self.n_actions),
            self.gamma / self.n_actions
        )

        for m, model in enumerate(self.models):
            greedy_action = int(np.argmax(model.predict(context)))
            probabilities[m, greedy_action] += 1 - self.gamma

        return probabilities

    def select_action(self, context):
        """
        Returns the action, the selected model, the model-selection
        probability, and the marginal probability of the action.
        """
        # Action distributions of all models (computed once)
        action_probabilities = self.get_model_action_probabilities(context)

        # Model-selection probabilities before the model is selected
        model_probabilities = self.exp3.get_probabilities()

        # Marginal action distribution under NeuralBandit2
        marginal_probabilities = model_probabilities @ action_probabilities

        # EXP3 selects one model
        model_idx, model_probability = self.exp3.select_model()

        # The selected model samples an action from its own distribution
        selected_model = self.models[model_idx]
        action = int(
            selected_model.rng.choice(
                self.n_actions,
                p=action_probabilities[model_idx]
            )
        )

        action_probability = float(marginal_probabilities[action])

        return action, model_idx, model_probability, action_probability

    def update(
        self,
        context,
        action,
        reward,
        model_idx,
        model_probability,
        action_probability
    ):
        # Update the network of the observed action in every model
        losses = [
            model.update(
                context=context,
                action=action,
                reward=reward,
                probability=action_probability
            )
            for model in self.models
        ]

        # Update EXP3 using the selected model's reward
        self.exp3.update(
            model_idx=model_idx,
            reward=reward,
            probability=model_probability
        )

        return losses