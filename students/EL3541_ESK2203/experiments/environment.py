
import numpy as np


class SyntheticEnvironment:

    def __init__(
        self,
        n_arms=3,
        drift_interval=None,
        seed=42
    ):
        self.n_arms = n_arms
        self.input_dim = n_arms
        self.drift_interval = drift_interval
        self.rng = np.random.default_rng(seed)

    def get_round(self, t):

        # Generate a random context
        domain = int(
            self.rng.integers(0, self.n_arms)
        )

        context = np.zeros(
            self.input_dim,
            dtype=np.float32
        )

        context[domain] = 1.0

        # Determine the current drift phase
        if self.drift_interval is None:
            phase = 0
        else:
            phase = t // self.drift_interval

        # Circular permutation of the correct arm
        correct_arm = (
            domain + phase
        ) % self.n_arms

        # Construct the reward vector
        rewards = np.zeros(
            self.n_arms,
            dtype=int
        )

        rewards[correct_arm] = 1

        return context, rewards