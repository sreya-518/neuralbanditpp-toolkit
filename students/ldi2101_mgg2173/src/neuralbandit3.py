import numpy as np

from .neuralbandit1 import NeuralBandit1, sigmoid
from .exp3 import EXP3


class NeuralBandit3:
    """
    NeuralBandit3 (Allesiardo, Féraud and Bouneffouf, 2014), Algorithm 3.

    A committee of NeuralBandit1 models with different hidden-layer sizes
    and learning rates, with one independent EXP3 instance per action.

    At each round:
      1. For each action k, EXP3_k selects a model m_k.
      2. The score of action k is the prediction of the action-k network
         of model m_k.
      3. The greedy action is the one with the highest score, and the
         played action is sampled with epsilon-greedy exploration (gamma).
      4. The network of the played action is updated in every model.
      5. Only the EXP3 instance of the played action is updated.

    Importance weight (not specified in the paper), set with
    importance_probability:

    - "conditional" (default): the probability of the played action given
      the models selected in this round, P(a | m_1, ..., m_K).
    - "marginal": the probability of the played action under the complete
      NeuralBandit3 policy, averaging over the model selections of all
      EXP3 instances (the same choice as in our NeuralBandit2). It is
      computed exactly, since the EXP3 instances select models independently.

    Both choices keep the update unbiased (Theorem 1).

    Optional modifications (NOT part of the original algorithm, used only
    in the analysis of Notebook 06):

    - model_selection="hedge": since the predictions of all models for the
      played action are observable, the model-selection weights of that
      action are updated for every model (full information), using the
      gain 1 - (prediction - reward)^2. With the default "exp3", only the
      selected model is updated, using the observed reward.
    - max_importance_weight: caps the importance weight 1 / P(a) used in
      the network updates (clipped importance weighting).
    """

    def __init__(
        self,
        input_dim,
        n_actions=7,
        hidden_dims=(1, 5, 25, 50, 100),
        learning_rates=(0.01, 0.1, 1.0),
        gamma=0.005,
        gamma_model=0.1,
        importance_probability="conditional",
        model_selection="exp3",
        max_importance_weight=None,
        seed=710
    ):
        if importance_probability not in ("conditional", "marginal"):
            raise ValueError("importance_probability must be 'conditional' or 'marginal'.")

        if model_selection not in ("exp3", "hedge"):
            raise ValueError("model_selection must be 'exp3' or 'hedge'.")

        self.importance_probability = importance_probability

        self.n_actions = n_actions
        self.gamma = gamma
        self.model_selection = model_selection
        self.max_importance_weight = max_importance_weight

        # Same 15 configurations as NeuralBandit2
        self.configurations = [
            (hidden_dim, learning_rate)
            for hidden_dim in hidden_dims
            for learning_rate in learning_rates
        ]
        self.n_models = len(self.configurations)

        # Independent random streams for models, EXP3 instances and actions
        seed_sequences = np.random.SeedSequence(seed).spawn(
            self.n_models + self.n_actions + 1
        )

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

        # One independent EXP3 for each action
        self.exp3 = [
            EXP3(
                n_models=self.n_models,
                gamma_model=gamma_model,
                seed=seed_sequences[self.n_models + k]
            )
            for k in range(self.n_actions)
        ]

        self.rng = np.random.default_rng(seed_sequences[-1])

        # Models selected and scores in the last round (for diagnostics)
        self.last_selected_models = None
        self.last_scores = None

    def predict_action(self, model_idx, action, context):
        """
        Prediction of the network of one action in one model.
        """
        model = self.models[model_idx]
        x = np.asarray(context, dtype=np.float64)

        hidden = sigmoid(model.W1[action] @ x + model.b1[action])
        return sigmoid(model.W2[action] @ hidden + model.b2[action])

    def get_marginal_action_probabilities(self, context):
        """
        Exact probability of playing each action under the complete policy:
        P(a) = gamma / K + (1 - gamma) * P(a is greedy), where the greedy
        action depends on the models drawn independently by each EXP3.
        """
        K = self.n_actions

        # Predictions of every model for every action: (K, M)
        values = np.stack([model.predict(context) for model in self.models]).T

        # Model-selection probabilities of each action's EXP3: (K, M)
        selection = np.stack([exp3.get_probabilities() for exp3 in self.exp3])

        # F[k, a, m]: probability that the score of action k is below the
        # value of action a under model m (ties count as one half)
        below = (values[:, :, None, None] < values[None, None, :, :]).astype(float)
        ties = (values[:, :, None, None] == values[None, None, :, :]).astype(float)
        F = np.einsum("kj,kjam->kam", selection, below + 0.5 * ties)
        F[np.arange(K), np.arange(K), :] = 1.0

        # Probability that each action is the greedy action
        p_greedy = (selection * np.prod(F, axis=0)).sum(axis=1)
        p_greedy /= p_greedy.sum()

        return self.gamma / K + (1 - self.gamma) * p_greedy

    def select_action(self, context):
        """
        Returns the action, the model that scored it, the EXP3 probability
        of that model, and the probability of the action.
        """
        selected_models = np.zeros(self.n_actions, dtype=int)
        model_probabilities = np.zeros(self.n_actions)
        scores = np.zeros(self.n_actions)

        # Each action selects its own model and is scored by it
        for k in range(self.n_actions):
            model_idx, probability = self.exp3[k].select_model()

            selected_models[k] = model_idx
            model_probabilities[k] = probability
            scores[k] = self.predict_action(model_idx, k, context)

        # Greedy action; ties (e.g. saturated predictions) are broken at random
        best_actions = np.flatnonzero(scores == scores.max())
        greedy_action = int(self.rng.choice(best_actions))

        # Epsilon-greedy action selection

        action_probabilities = np.full(
            self.n_actions,
            self.gamma / self.n_actions
        )
        action_probabilities[greedy_action] += 1 - self.gamma

        action = int(self.rng.choice(self.n_actions, p=action_probabilities))

        self.last_selected_models = selected_models
        self.last_scores = scores

        if self.importance_probability == "marginal":
            probability = self.get_marginal_action_probabilities(context)[action]
        else:
            probability = action_probabilities[action]

        return (
            action,
            int(selected_models[action]),
            float(model_probabilities[action]),
            float(probability)
        )

    def update(
        self,
        context,
        action,
        reward,
        model_idx,
        model_probability,
        action_probability
    ):
        # Probability used for the importance weight (optionally clipped)
        update_probability = action_probability

        if self.max_importance_weight is not None:
            update_probability = max(
                action_probability,
                1.0 / self.max_importance_weight
            )

        # Predictions of all models for the played action, before the update
        if self.model_selection == "hedge":
            predictions = np.array([
                self.predict_action(m, action, context)
                for m in range(self.n_models)
            ])

        # Update the network of the played action in every model
        losses = [
            model.update(
                context=context,
                action=action,
                reward=reward,
                probability=update_probability
            )
            for model in self.models
        ]

        exp3 = self.exp3[action]

        if self.model_selection == "exp3":
            # Original algorithm: update only the selected model
            exp3.update(
                model_idx=model_idx,
                reward=reward,
                probability=model_probability
            )
        else:
            # Full-information update of every model, based on the
            # accuracy of its prediction for the played action
            gains = 1.0 - (predictions - reward) ** 2
            exp3.log_weights += exp3.gamma_model * gains / exp3.n_models

        return losses