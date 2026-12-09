"""Evaluator-owned cache and a one-feedback-per-question interaction protocol.

The policy is handed only an Observation.x and its selected scalar reward.
Private arrays are a software protocol boundary, not an adversarial sandbox.
"""
from dataclasses import dataclass
import numpy as np


def bounded_reward(matches, costs, penalty, cost_cap):
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError('penalty must be finite and nonnegative')
    if not np.isfinite(cost_cap) or cost_cap <= 0:
        raise ValueError('cost_cap must be positive')
    matches, costs = np.asarray(matches), np.asarray(costs)
    if not np.isfinite(matches).all() or not np.isfinite(costs).all():
        raise ValueError('feedback must be finite')
    if np.any((matches != 0) & (matches != 1)) or np.any(costs < 0):
        raise ValueError('invalid numerical-match or cost feedback')
    return (matches + penalty * (1 - np.minimum(costs / cost_cap, 1))) / (1 + penalty)


@dataclass(frozen=True)
class Observation:
    sample_id: str
    x: np.ndarray


@dataclass(frozen=True)
class SelectedFeedback:
    sample_id: str
    action: int
    reward: float
    numeric_match: int
    historical_cost_usd: float


class CachedBanditEnvironment:
    """A fresh environment is required for an independent training run.

    next_context() -> step(action) must alternate. Every index occurs once.
    A policy must not retain the environment; orchestration owns this object.
    """
    def __init__(self, X, ids, matches, costs, *, penalty, cost_cap, order=None):
        # Snapshot evaluator inputs: later caller edits must not change the
        # feedback cache or make labels/costs disagree with cached rewards.
        self._X = np.array(X, dtype=float, copy=True)
        self._ids = tuple(ids)
        self._matches = np.array(matches, copy=True)
        self._costs = np.array(costs, dtype=float, copy=True)
        if self._X.ndim != 2 or self._matches.ndim != 2 or self._costs.shape != self._matches.shape:
            raise ValueError('invalid context or feedback shape')
        if len(self._X) != len(self._ids) or len(self._X) != len(self._matches):
            raise ValueError('context/feedback alignment mismatch')
        if len(set(self._ids)) != len(self._ids) or not np.isfinite(self._X).all():
            raise ValueError('duplicate IDs or nonfinite contexts')
        self._rewards = bounded_reward(self._matches, self._costs, penalty, cost_cap)
        self.n_actions = self._matches.shape[1]
        self._order = np.arange(len(self._ids)) if order is None else np.array(order,dtype=int,copy=True)
        if len(self._order) != len(self._ids) or not np.array_equal(np.sort(self._order),np.arange(len(self._ids))):
            raise ValueError('order must use each question exactly once')
        self._cursor = 0
        self._pending = None
        self.interactions = 0

    def next_context(self):
        if self._pending is not None:
            raise RuntimeError('select one action before requesting the next context')
        if self._cursor == len(self._order):
            raise StopIteration
        i = int(self._order[self._cursor])
        self._pending = i
        x = self._X[i].copy()
        x.flags.writeable = False
        return Observation(self._ids[i], x)

    def step(self, action):
        if self._pending is None:
            raise RuntimeError('feedback requires one pending context')
        if isinstance(action, bool) or not isinstance(action,(int,np.integer)) or not 0 <= action < self.n_actions:
            raise ValueError('invalid action')
        i = self._pending
        answer = SelectedFeedback(self._ids[i], int(action), float(self._rewards[i,action]),
                                  int(self._matches[i,action]), float(self._costs[i,action]))
        self._pending = None
        self._cursor += 1
        self.interactions += 1
        return answer
