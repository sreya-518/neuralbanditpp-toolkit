"""uniform random play. the floor every other policy has to beat (1/7 on covertype)."""
from nbpp.algorithms.base import Policy


class UniformRandom(Policy):
    def act(self, context):
        return int(self.rng.integers(self.n_actions))

    def update(self, context, action, reward):
        # nothing to learn, kept so the runner can treat it like any other policy
        pass
