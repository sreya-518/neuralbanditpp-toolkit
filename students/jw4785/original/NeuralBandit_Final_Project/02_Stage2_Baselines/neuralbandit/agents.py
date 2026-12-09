"""NumPy implementations of NeuralBandit1 and contextual-bandit baselines.

NeuralBandit1 follows Algorithm 1 of Allesiardo et al. (2014),
https://arxiv.org/html/1409.8191v1 . Implementation conventions are recorded
in algorithm_notes.md. All classes consume selected-action feedback only.
"""

from __future__ import annotations

import json
import numpy as np


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _context(x, n_features):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (n_features,) or not np.all(np.isfinite(x)):
        raise ValueError(f"context must contain {n_features} finite values")
    return x


def _feedback(action, reward, propensity, n_actions):
    if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or not 0 <= action < n_actions:
        raise ValueError("action is outside the action set")
    if not np.isfinite(reward) or not 0 <= reward <= 1:
        raise ValueError("reward must be finite and in [0, 1]")
    if not np.isfinite(propensity) or not 0 < propensity <= 1:
        raise ValueError("propensity must be finite and in (0, 1]")


def _sigmoid(z):
    """Sigmoid without exponential overflow; no logit/gradient clipping."""
    z = np.asarray(z, dtype=np.float64)
    result = np.empty_like(z)
    positive = z >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    result[~positive] = exp_z / (1.0 + exp_z)
    return result


class _Policy:
    def select(self, x, explore=True):
        probabilities = self.probabilities(x, explore=explore)
        action = int(self.rng.choice(self.n_actions, p=probabilities))
        return action, float(probabilities[action])

    def _base_state(self):
        return {
            "class": type(self).__name__,
            "n_actions": self.n_actions,
            "rng_state_json": json.dumps(self.rng.bit_generator.state, sort_keys=True),
        }


class NeuralBandit1(_Policy):
    """Independent sigmoid networks with inverse-propensity SGD.

    Each network has d*C input/hidden and C hidden/output weights and no
    explicit biases, matching the paper's stated connection count. The loss
    is 0.5*(prediction-reward)**2. Ties use the first action index.

    ``explore=False`` removes epsilon exploration for frozen evaluation.
    ``update`` requires the propensity used when the action was selected;
    it does not recompute a potentially changed policy's propensity.
    """

    def __init__(self, n_features, n_actions, hidden_size=25,
                 learning_rate=0.01, epsilon=0.1, seed=0):
        self.n_features = _positive_integer(n_features, "n_features")
        self.n_actions = _positive_integer(n_actions, "n_actions")
        self.hidden_size = _positive_integer(hidden_size, "hidden_size")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        self.learning_rate = float(learning_rate)
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(seed)
        # nextafter excludes the lower endpoint of the paper's open interval.
        low = np.nextafter(-0.5, 0.0)
        self.W1 = self.rng.uniform(low, 0.5, (self.n_actions, self.n_features, self.hidden_size))
        self.W2 = self.rng.uniform(low, 0.5, (self.n_actions, self.hidden_size))
        self.n_updates = 0

    def predict(self, x):
        x = _context(x, self.n_features)
        hidden = _sigmoid(np.einsum("d,kdh->kh", x, self.W1))
        return _sigmoid(np.einsum("kh,kh->k", hidden, self.W2))

    def probabilities(self, x, explore=True):
        winner = int(np.argmax(self.predict(x)))
        epsilon = self.epsilon if explore else 0.0
        probabilities = np.full(self.n_actions, epsilon / self.n_actions)
        probabilities[winner] += 1.0 - epsilon
        return probabilities

    def update(self, x, action, reward, propensity):
        x = _context(x, self.n_features)
        _feedback(action, reward, propensity, self.n_actions)
        hidden = _sigmoid(x @ self.W1[action])
        prediction = float(_sigmoid(np.dot(hidden, self.W2[action])))
        output_delta = (prediction - float(reward)) * prediction * (1.0 - prediction)
        # Compute both gradients from the SAME pre-update parameters.
        grad_W2 = output_delta * hidden
        hidden_delta = output_delta * self.W2[action] * hidden * (1.0 - hidden)
        grad_W1 = np.outer(x, hidden_delta)
        step = self.learning_rate / float(propensity)
        self.W1[action] -= step * grad_W1
        self.W2[action] -= step * grad_W2
        self.n_updates += 1

    def state_dict(self):
        return {
            **self._base_state(),
            "n_features": self.n_features,
            "hidden_size": self.hidden_size,
            "learning_rate": self.learning_rate,
            "epsilon": self.epsilon,
            "W1": self.W1.copy(),
            "W2": self.W2.copy(),
            "n_updates": self.n_updates,
        }


class FixedMixture(_Policy):
    """Context-independent mixture, retained during frozen evaluation."""

    def __init__(self, probabilities, seed=0):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if probabilities.ndim != 1 or len(probabilities) == 0:
            raise ValueError("probabilities must be a nonempty vector")
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
            raise ValueError("probabilities must be nonnegative and finite")
        if not np.isclose(probabilities.sum(), 1.0, rtol=0, atol=1e-12):
            raise ValueError("probabilities must sum to one")
        self.weights = probabilities.copy() / probabilities.sum()
        self.n_actions = len(probabilities)
        self.rng = np.random.default_rng(seed)

    def probabilities(self, x=None, explore=True):
        return self.weights.copy()

    def update(self, x, action, reward, propensity):
        _feedback(action, reward, propensity, self.n_actions)

    def state_dict(self):
        return {**self._base_state(), "weights": self.weights.copy()}


class RandomPolicy(FixedMixture):
    def __init__(self, n_actions, seed=0):
        n_actions = _positive_integer(n_actions, "n_actions")
        super().__init__(np.full(n_actions, 1.0 / n_actions), seed=seed)


class FixedPolicy(FixedMixture):
    def __init__(self, n_actions, action=0, seed=0):
        n_actions = _positive_integer(n_actions, "n_actions")
        _feedback(action, 0.0, 1.0, n_actions)
        weights = np.zeros(n_actions)
        weights[action] = 1.0
        super().__init__(weights, seed=seed)


class LinUCB(_Policy):
    """Disjoint ridge LinUCB, with ridge parameter 1 and first-index ties.

    Sherman-Morrison updates maintain A_inv. The selected reward is used
    directly, as in LinUCB; inverse propensity applies to NeuralBandit1,
    not to this regression baseline. ``explore=False`` removes the UCB bonus.
    """

    def __init__(self, n_features, n_actions, alpha=1.0, seed=0):
        self.n_features = _positive_integer(n_features, "n_features")
        self.n_actions = _positive_integer(n_actions, "n_actions")
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be nonnegative and finite")
        self.alpha = float(alpha)
        self.rng = np.random.default_rng(seed)
        self.A_inv = np.repeat(np.eye(self.n_features)[None, :, :], self.n_actions, axis=0)
        self.b = np.zeros((self.n_actions, self.n_features))
        self.n_updates = 0

    def predict(self, x):
        x = _context(x, self.n_features)
        theta = np.einsum("kij,kj->ki", self.A_inv, self.b)
        return np.einsum("ki,i->k", theta, x)

    def probabilities(self, x, explore=True):
        x = _context(x, self.n_features)
        scores = self.predict(x)
        if explore:
            variance = np.einsum("i,kij,j->k", x, self.A_inv, x)
            # A_inv is positive definite; max removes negative roundoff only.
            scores = scores + self.alpha * np.sqrt(np.maximum(variance, 0.0))
        probabilities = np.zeros(self.n_actions)
        probabilities[int(np.argmax(scores))] = 1.0
        return probabilities

    def update(self, x, action, reward, propensity):
        x = _context(x, self.n_features)
        _feedback(action, reward, propensity, self.n_actions)
        inverse_x = self.A_inv[action] @ x
        denominator = 1.0 + np.dot(x, inverse_x)
        self.A_inv[action] -= np.outer(inverse_x, inverse_x) / denominator
        self.b[action] += float(reward) * x
        self.n_updates += 1

    def state_dict(self):
        return {
            **self._base_state(),
            "n_features": self.n_features,
            "alpha": self.alpha,
            "A_inv": self.A_inv.copy(),
            "b": self.b.copy(),
            "n_updates": self.n_updates,
        }
