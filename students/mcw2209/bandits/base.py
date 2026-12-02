"""Shared bandit interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Bandit(ABC):
    n_arms: int

    @abstractmethod
    def select(self, x: np.ndarray) -> tuple[int, float]:
        """Choose an arm for context x. Returns (arm, probability it was chosen)."""

    @abstractmethod
    def update(self, x: np.ndarray, arm: int, reward: float, prob: float) -> None:
        """Learn from the reward of the played arm only."""

    def diagnostics(self) -> dict:
        """Extra scalars/vectors logged to the CSV at each log step (e.g. EXP3 weights)."""
        return {}

    def snapshot_arrays(self) -> dict:
        """Larger arrays stored per log step in <seed>.npz (e.g. NB3 per-model counts)."""
        return {}


class IWScale:
    """Learning-rate multiplier from the played arm's probability (picklable).

    true    -> 1/p              (paper, Theorem 1; unbiased)
    false   -> 1                (biased toward the greedy arm)
    clipped -> min(1/p, clip)   (bounded; biased only for p < 1/clip)
    Works elementwise on arrays of probabilities (one per model).
    """

    def __init__(self, mode: bool | str, clip: float = 10.0):
        if mode is True or mode == "true":
            self.mode = "true"
        elif mode is False or mode == "false":
            self.mode = "false"
        elif mode == "clipped":
            if clip < 1:
                raise ValueError("iw_clip must be >= 1")
            self.mode = "clipped"
        else:
            raise ValueError(f"importance_weighting must be true, false or 'clipped', got {mode!r}")
        self.clip = clip

    def __call__(self, p):
        p = np.asarray(p, dtype=np.float64)
        if self.mode == "true":
            return 1.0 / p
        if self.mode == "false":
            return np.ones_like(p)
        return np.minimum(1.0 / p, self.clip)


def iw_scale_fn(mode: bool | str, clip: float = 10.0) -> IWScale:
    return IWScale(mode, clip)


def epsilon_greedy_probs(scores: np.ndarray, gamma: float) -> tuple[np.ndarray, int]:
    """P(k) = (1 - gamma) 1[k = argmax] + gamma / K. Ties go to the lowest index."""
    k = len(scores)
    best = int(np.argmax(scores))
    p = np.full(k, gamma / k)
    p[best] += 1.0 - gamma
    return p, best
