"""Uniform, age-weighted and alarm-weighted sampling from completed rounds."""

from copy import deepcopy
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np
import torch


@dataclass(frozen=True)
class Experience:
    round: int
    context: np.ndarray
    action: int
    reward: int
    action_probability: float


class ReplayBuffer:
    """Store contexts as rows of a compact array, with a ring for fixed windows."""

    def __init__(self, context_dim, capacity, rng):
        if capacity is not None and (
            not isinstance(capacity, Integral) or isinstance(capacity, bool) or capacity <= 0
        ):
            raise ValueError("Replay window size must be a positive integer")
        self.context_dim = context_dim
        self.capacity = capacity
        self.rng = rng
        self.size = 0
        self.next_index = 0
        self._allocate(capacity if capacity is not None else 1024, np.uint8)

    def _allocate(self, length, context_dtype):
        self.rounds = np.empty(length, dtype=np.int64)
        self.contexts = np.empty((length, self.context_dim), dtype=context_dtype)
        self.actions = np.empty(length, dtype=np.int32)
        self.rewards = np.empty(length, dtype=np.uint8)
        self.probabilities = np.empty(length, dtype=np.float64)

    def _resize(self, length, context_dtype):
        previous = self._arrays()
        self._allocate(length, context_dtype)
        for name, array in self._arrays().items():
            array[:self.size] = previous[name][:self.size]

    def _arrays(self):
        return {name: getattr(self, name) for name in (
            "rounds", "contexts", "actions", "rewards", "probabilities"
        )}

    def append(self, record: Experience):
        if self.size and record.round != self.latest_round + 1:
            raise ValueError("Replay experiences must arrive in consecutive rounds")
        context = np.asarray(record.context)
        if self.contexts.dtype == np.uint8 and context.dtype != np.bool_ and (
            context.dtype != np.uint8 or np.max(context) > 1
        ) and not np.all((context == 0) | (context == 1)):
            self._resize(len(self.rounds), np.float32)
        if self.capacity is None and self.next_index == len(self.rounds):
            self._resize(2 * len(self.rounds), self.contexts.dtype)
        index = self.next_index
        self.rounds[index] = record.round
        self.contexts[index] = context
        self.actions[index] = record.action
        self.rewards[index] = record.reward
        self.probabilities[index] = record.action_probability
        self.size = min(self.size + 1, len(self.rounds))
        self.next_index = index + 1 if self.capacity is None else (index + 1) % self.capacity

    @property
    def latest_round(self):
        return int(self.rounds[self.next_index - 1]) if self.size else 0

    def sample(self, batch_size, *, round_, mode, last_alarm=None, alpha=1.0, half_life=500.0):
        count = min(batch_size, self.size)
        if not count:
            return []
        if self.latest_round >= round_:
            raise ValueError("Replay may only sample rounds preceding the current interaction")
        oldest = (self.next_index - self.size) % len(self.rounds)
        probabilities = None
        if mode == "decay":
            # Relative to the newest record, a common factor cancels on normalization.
            ages = self.size - 1 - np.arange(self.size)
            decay = math.log(2) / half_life
            exponent = -ages * decay if math.isfinite(decay) else np.where(ages == 0, 0.0, -np.inf)
            weights = np.exp(np.maximum(exponent, math.log(np.finfo(float).tiny)))
            probabilities = weights / weights.sum()
        elif mode == "alarm" and last_alarm is not None and alpha < 1:
            old_count = last_alarm - int(self.rounds[oldest])
            if 0 < old_count < self.size:
                weights = np.ones(self.size, dtype=np.float64)
                weights[:old_count] = max(alpha, np.finfo(float).tiny)
                probabilities = weights / weights.sum()
        choices = self.rng.choice(self.size, size=count, replace=False, p=probabilities)
        indices = (oldest + choices) % len(self.rounds)
        return [Experience(
            int(self.rounds[i]), self.contexts[i], int(self.actions[i]),
            int(self.rewards[i]), float(self.probabilities[i]),
        ) for i in indices]

    def state_dict(self):
        return {
            "size": self.size, "next_index": self.next_index, "allocated": len(self.rounds),
            "rng": deepcopy(self.rng.bit_generator.state),
            "arrays": {key: torch.from_numpy(data[:self.size].copy())
                       for key, data in self._arrays().items()},
        }

    def load_state_dict(self, state):
        size, next_index, allocated = state["size"], state["next_index"], state["allocated"]
        if not 0 <= size <= allocated or allocated <= 0:
            raise ValueError("Invalid replay checkpoint size")
        if self.capacity is None:
            valid_index = next_index == size
        else:
            valid_index = allocated == self.capacity and (
                0 <= next_index < allocated if size == allocated else next_index == size
            )
        if not valid_index:
            raise ValueError("Invalid replay checkpoint write position")
        contexts = state["arrays"]["contexts"].cpu().numpy()
        if contexts.dtype not in (np.dtype(np.uint8), np.dtype(np.float32)):
            raise ValueError("Invalid replay checkpoint context dtype")
        self._allocate(allocated, contexts.dtype)
        for name, target in self._arrays().items():
            source = state["arrays"][name].cpu().numpy()
            if source.shape != target[:size].shape or source.dtype != target.dtype:
                raise ValueError(f"Invalid replay checkpoint array: {name}")
            target[:size] = source
        if size:
            oldest = (next_index - size) % allocated
            rounds = self.rounds[(oldest + np.arange(size)) % allocated]
            if rounds[0] < 1 or (np.diff(rounds) != 1).any():
                raise ValueError("Replay checkpoint rounds are not consecutive")
        self.size = size
        self.next_index = next_index
        self.rng.bit_generator.state = deepcopy(state["rng"])
