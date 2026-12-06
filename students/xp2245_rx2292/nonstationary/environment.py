"""Contextual-bandit environment on Forest Cover Type, stationary or with class-rotation drift.

Each round shows one row (the context); the agent picks one of 7 actions and gets reward 1 only
if it is the true class. Only the chosen action's reward is revealed. With `drift_interval`, the
classes rotate 1->2, ..., 7->1 every `drift_interval` rounds (the paper's non-stationary setting).
"""
import numpy as np


class ForestBanditEnvironment:
    def __init__(self, X, y, seed=42, drift_interval=None):
        """
        drift_interval=None: stationary environment
        drift_interval=500_000: rotate labels every 500,000 rounds
        """
        if len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must have the same nonzero length.")

        if drift_interval is not None:
            if not isinstance(drift_interval, (int, np.integer)):
                raise ValueError("drift_interval must be an integer.")
            if drift_interval <= 0:
                raise ValueError("drift_interval must be positive.")

        self.X = X
        self._y = y
        self.n_actions = 7
        self.drift_interval = drift_interval

        # Separate RNG so model randomness does not change the data stream.
        rng = np.random.default_rng(seed)

        # Shuffle once, choose a random starting position, then loop.
        self.order = rng.permutation(len(y))
        self.start = int(rng.integers(len(y)))

        self.t = 0

    def _current_index(self):
        position = (self.start + self.t) % len(self.order)
        return self.order[position]

    def get_context(self):
        """Return current features without revealing the label."""
        return self.X[self._current_index()].copy()

    def step(self, action):
        """Return the chosen action's reward and advance one round."""
        if not isinstance(action, (int, np.integer)):
            raise ValueError("Action must be an integer.")
        if not 0 <= action < self.n_actions:
            raise ValueError("Action must be between 0 and 6.")

        index = self._current_index()

        shift = 0
        if self.drift_interval is not None:
            shift = self.t // self.drift_interval

        current_label = (int(self._y[index]) + shift) % self.n_actions
        reward = float(action == current_label)

        self.t += 1
        return reward

    def step_parallel(self, actions):
        """Rewards for several independent agents acting on the same context, then advance one round.
        Used only to run the 15 NeuralBandit1 configurations side by side."""
        index = self._current_index()
        shift = 0 if self.drift_interval is None else self.t // self.drift_interval
        current_label = (int(self._y[index]) + shift) % self.n_actions
        self.t += 1
        return (np.asarray(actions) == current_label).astype(np.float64)
