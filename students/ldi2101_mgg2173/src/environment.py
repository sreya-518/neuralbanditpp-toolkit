import numpy as np


class ContextualBanditEnvironment:
    """
    Contextual bandit environment built from a classification dataset.

    At round t, the environment reveals a context and returns a reward of 1
    if the selected action matches the (possibly rotated) true class, else 0.

    Non-stationarity follows the paper: every `drift_interval` rounds the
    classes are rotated cyclically (0 -> 1, 1 -> 2, ..., K-1 -> 0).
    """

    def __init__(self, X, y, n_actions=7, start_index=0, drift_interval=None):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)

        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError("X and y must have the same number of rows.")

        self.n_samples = len(self.y)
        self.n_features = self.X.shape[1]
        self.n_actions = n_actions

        # Labels must already be encoded as 0..n_actions-1
        if self.y.min() < 0 or self.y.max() >= n_actions:
            raise ValueError("Labels must be in the range 0..n_actions-1.")

        self.start_index = start_index % self.n_samples

        if drift_interval is not None and drift_interval <= 0:
            raise ValueError("drift_interval must be a positive integer or None.")
        self.drift_interval = drift_interval

    def get_index(self, t):
        # Cyclic access to simulate a continuous data stream
        return (self.start_index + t) % self.n_samples

    def get_context(self, t):
        return self.X[self.get_index(t)]

    def get_shift(self, t):
        # Number of class rotations applied at round t
        if self.drift_interval is None:
            return 0
        return t // self.drift_interval

    def get_optimal_action(self, t):
        # True (rotated) class at round t; used for evaluation only
        label = self.y[self.get_index(t)]
        return int((label + self.get_shift(t)) % self.n_actions)

    def get_reward(self, t, action):
        if not 0 <= action < self.n_actions:
            raise ValueError(f"Invalid action {action}.")
        return int(action == self.get_optimal_action(t))