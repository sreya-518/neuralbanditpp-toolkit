"""Policy interface shared by all bandit algorithms."""
from typing import Protocol

import numpy as np


class Policy(Protocol):
    """Bandit policy: ``select`` then ``update``, once each per round.

    ``update`` must follow the ``select`` of the same round: policies keep per-round
    state from ``select`` (NB1/NB2/NB3: ``last_probs``, ``last_best``; NB2: ``last_model``;
    NB3: ``last_models``; Banditron: ``last_probs``, ``last_best``). ``active`` lists the
    distinct indices where ``x == 1``.
    """

    def select(self, active: np.ndarray, x: np.ndarray) -> int: ...

    def update(self, active: np.ndarray, x: np.ndarray, action: int, reward: float) -> None: ...
