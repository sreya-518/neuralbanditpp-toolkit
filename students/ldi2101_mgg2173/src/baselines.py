import numpy as np


def _argmax_random_tie(scores, rng):
    best = np.flatnonzero(scores == scores.max())
    return int(rng.choice(best)) if len(best) > 1 else int(best[0])


class LinUCB:
    """
    Disjoint LinUCB (Li et al., 2010): one ridge-regression model per action.

    Score of action a: theta_a . x + alpha * sqrt(x^T A_a^{-1} x), with A_a = I + sum x x^T,
    b_a = sum r x over the interactions in which a was played, and theta_a = A_a^{-1} b_a.
    A_a^{-1} is updated with the Sherman-Morrison formula (O(d^2) per update).
    """

    def __init__(self, input_dim, n_actions=7, alpha=1.0, seed=710):
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.A_inv = np.tile(np.eye(input_dim), (n_actions, 1, 1))
        self.b = np.zeros((n_actions, input_dim))

    def _mean_and_width(self, context):
        A_inv_x = self.A_inv @ context
        mean = np.einsum("kij,kj->ki", self.A_inv, self.b) @ context
        width = np.sqrt(np.maximum(A_inv_x @ context, 0.0))
        return mean, width

    def select_action(self, context):
        mean, width = self._mean_and_width(context)
        return _argmax_random_tie(mean + self.alpha * width, self.rng)

    def update(self, context, action, reward):
        A_inv_x = self.A_inv[action] @ context
        self.A_inv[action] -= np.outer(A_inv_x, A_inv_x) / (1.0 + context @ A_inv_x)
        self.b[action] += reward * context


class LinearThompsonSampling(LinUCB):
    """
    Contextual Thompson Sampling (Agrawal and Goyal, 2013) with one linear model per action.

    For each action, theta_a is sampled from N(theta_a_hat, v^2 A_a^{-1}). Only x . theta_a is
    needed, and it follows N(x . theta_a_hat, v^2 x^T A_a^{-1} x), so it is sampled directly.
    """

    def __init__(self, input_dim, n_actions=7, v=0.1, seed=710):
        super().__init__(input_dim, n_actions, alpha=0.0, seed=seed)
        self.v = v

    def select_action(self, context):
        mean, width = self._mean_and_width(context)
        samples = mean + self.v * width * self.rng.standard_normal(len(mean))
        return _argmax_random_tie(samples, self.rng)


class Banditron:
    """
    Banditron (Kakade, Shalev-Shwartz and Tewari, 2008): a multiclass perceptron with
    epsilon-greedy exploration and an importance-weighted update.
    """

    def __init__(self, input_dim, n_actions=7, gamma=0.014, seed=710):
        self.n_actions = n_actions
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((n_actions, input_dim))
        self.last_greedy = None
        self.last_probabilities = None

    def select_action(self, context):
        greedy = _argmax_random_tie(self.W @ context, self.rng)
        probabilities = np.full(self.n_actions, self.gamma / self.n_actions)
        probabilities[greedy] += 1 - self.gamma
        self.last_greedy, self.last_probabilities = greedy, probabilities
        return int(self.rng.choice(self.n_actions, p=probabilities))

    def update(self, context, action, reward):
        # U[r] = x * (1[reward = 1 and r = action] / P(action) - 1[r = greedy])
        self.W[self.last_greedy] -= context
        if reward:
            self.W[action] += context / self.last_probabilities[action]
