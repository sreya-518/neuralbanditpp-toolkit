"""Uniformly random arm selection."""


class Random:
    def __init__(self, n_arms, rng):
        self.n_arms = n_arms
        self.rng = rng

    def act(self, x):
        return int(self.rng.integers(self.n_arms))

    def update(self, x, arm, reward):
        pass
