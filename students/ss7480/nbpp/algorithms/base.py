"""the one interface every policy implements, so the runner never changes."""
from abc import ABC, abstractmethod

import numpy as np


class Policy(ABC):
    """a contextual bandit policy: pick an action, then learn from that action's reward only."""

    def __init__(self, n_features: int, n_actions: int, seed: int = 0):
        self.n_features = n_features
        self.n_actions = n_actions
        # each policy owns its rng so the stream's randomness stays identical across policies
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def act(self, context: np.ndarray) -> int:
        """return the action to play for this context."""

    @abstractmethod
    def update(self, context: np.ndarray, action: int, reward: float) -> None:
        """learn from the reward of the action that was played (bandit feedback)."""

    def cost(self) -> dict:
        """networks evaluated / updated per round and parameter count, for compute matching."""
        return {"nets_evaluated": 0, "nets_updated": 0, "params": 0}
