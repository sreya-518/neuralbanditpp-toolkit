import numpy as np


def sigmoid(z):
    # Clipping avoids overflow warnings; the result is unchanged in float64
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class NeuralBandit1:
    """
    NeuralBandit1 (Allesiardo, Féraud and Bouneffouf, 2014).

    One multilayer perceptron per action, each with one hidden layer and
    sigmoid activations, trained online with a quadratic loss.

    The weights of the K networks are stored together in NumPy arrays so that
    all K reward predictions are computed in a single operation:

        W1: (K, C, D)   input -> hidden weights
        b1: (K, C)      hidden biases
        W2: (K, C)      hidden -> output weights
        b2: (K,)        output biases

    where K is the number of actions, C the number of hidden neurons and
    D the number of input features.
    """

    def __init__(
        self,
        input_dim,
        n_actions=7,
        hidden_dim=5,
        learning_rate=0.01,
        gamma=0.005,
        seed=710
    ):
        # Local random generator (does not affect other agents)
        self.rng = np.random.default_rng(seed)

        # Store hyperparameters
        self.input_dim = input_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.gamma = gamma

        K, C, D = n_actions, hidden_dim, input_dim

        # Weights initialized uniformly in [-0.5, 0.5] (Algorithm 1)
        self.W1 = self.rng.uniform(-0.5, 0.5, size=(K, C, D))
        self.W2 = self.rng.uniform(-0.5, 0.5, size=(K, C))

        # Biases initialized to zero (implementation choice)
        self.b1 = np.zeros((K, C))
        self.b2 = np.zeros(K)

    def predict(self, context):
        """
        Predict the reward of every action for a given context.
        Returns an array of shape (K,).
        """
        x = np.asarray(context, dtype=np.float64)

        # Hidden layer for all K networks at once: (K, C)
        hidden = sigmoid(np.einsum("kcd,d->kc", self.W1, x) + self.b1)

        # Output layer for all K networks at once: (K,)
        return sigmoid(np.einsum("kc,kc->k", self.W2, hidden) + self.b2)

    def get_action_probabilities(self, context):
        """
        Compute P_t(k) = (1 - gamma) * 1[k = k_hat] + gamma / K.
        """
        predicted_rewards = self.predict(context)
        greedy_index = int(np.argmax(predicted_rewards))

        probabilities = np.full(self.n_actions, self.gamma / self.n_actions)
        probabilities[greedy_index] += 1 - self.gamma

        return probabilities, predicted_rewards

    def select_action(self, context):
        """
        Sample an action from P_t.
        Returns the action, its selection probability and all predictions.
        """
        probabilities, predicted_rewards = self.get_action_probabilities(context)

        action = int(self.rng.choice(self.n_actions, p=probabilities))
        selection_probability = probabilities[action]

        return action, selection_probability, predicted_rewards

    def update(self, context, action, reward, probability):
        """
        Importance-weighted update of the network of the played action only:

            L_t = (1 / (2 * P_t(a_t))) * (N^{a_t}(x_t) - r_t)^2

        Gradients are computed with explicit backpropagation.
        Returns the importance-weighted loss.
        """
        k = action
        x = np.asarray(context, dtype=np.float64)

        # Forward pass for the selected network only
        hidden = sigmoid(self.W1[k] @ x + self.b1[k])
        output = sigmoid(self.W2[k] @ hidden + self.b2[k])

        # Importance weight
        weight = 1.0 / probability

        # Backpropagation (sigmoid derivative: s * (1 - s))
        delta_output = (output - reward) * output * (1 - output) * weight
        delta_hidden = delta_output * self.W2[k] * hidden * (1 - hidden)

        # Gradient descent step
        lr = self.learning_rate
        self.W2[k] -= lr * delta_output * hidden
        self.b2[k] -= lr * delta_output
        self.W1[k] -= lr * np.outer(delta_hidden, x)
        self.b1[k] -= lr * delta_hidden

        return 0.5 * weight * (output - reward) ** 2