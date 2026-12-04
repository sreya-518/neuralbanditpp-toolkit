import numpy as np


class CovertypeEnvironment:

    def __init__(
        self,
        dataset_path="data/covertype.npz",
        drift_interval=None,
        seed=42
    ):

        with np.load(dataset_path) as data:
            self.X = data["X"]
            self.y = data["y"]

        self.n_samples = len(self.y)
        self.input_dim = self.X.shape[1]
        self.n_arms = 7

        self.drift_interval = drift_interval

        self.rng = np.random.default_rng(seed)

        # Start at a random position in the dataset.
        self.start_index = int(
            self.rng.integers(0, self.n_samples)
        )

    def get_round(self, t):

        # Loop through the dataset.
        index = (
            self.start_index + t
        ) % self.n_samples

        context = self.X[index]

        original_label = int(self.y[index])

        # Determine the current drift phase.
        if self.drift_interval is None:
            phase = 0
        else:
            phase = t // self.drift_interval

        # Rotate class labels after each drift.
        correct_arm = (
            original_label + phase
        ) % self.n_arms

        # Construct the reward vector.
        rewards = np.zeros(
            self.n_arms,
            dtype=int
        )

        rewards[correct_arm] = 1

        return context, rewards