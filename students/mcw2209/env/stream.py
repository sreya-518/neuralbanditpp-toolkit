"""Covertype as a looping contextual-bandit stream.

At step t (0-based) the stream serves row (offset + t) mod N of the once-shuffled
dataset. With drift enabled, labels are rotated every `drift_every` steps,
1->2, ..., 7->1, i.e. in 0-based arms: label -> (label + t // drift_every) mod K.

Reward of arm a at step t is 1[a == label_t]. Only the played arm's reward
should be revealed to the bandit; the runner is responsible for that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "processed" / "covertype_94.npz"
N_ARMS = 7


def load_covertype(path: str | Path = DEFAULT_DATA) -> tuple[np.ndarray, np.ndarray]:
    """Return X (N, 94) uint8 and y (N,) int64 in [0, 6]."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python data/prepare_covertype.py`")
    with np.load(path) as d:
        X, y = d["X"], d["y"].astype(np.int64)
    assert X.shape[1] == 94, X.shape
    return X, y


def random_offset(n: int, rng: np.random.Generator) -> int:
    return int(rng.integers(n))


class Stream:
    """Indexable / iterable stream of (context, label) over a fixed horizon.

    Indices and (possibly rotated) labels for the whole horizon are precomputed,
    so per-step access is two array lookups.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        horizon: int,
        offset: int = 0,
        drift_every: int | None = None,
        n_arms: int = N_ARMS,
        dtype=np.float32,
    ):
        if len(X) != len(y):
            raise ValueError("X and y length mismatch")
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if drift_every is not None and drift_every <= 0:
            raise ValueError("drift_every must be positive or None")
        n = len(y)
        self.X = X
        self.n = n
        self.horizon = int(horizon)
        self.offset = int(offset) % n
        self.drift_every = drift_every
        self.n_arms = n_arms
        self.dtype = dtype

        t = np.arange(self.horizon, dtype=np.int64)
        self.indices = (self.offset + t) % n
        labels = np.asarray(y, dtype=np.int64)[self.indices]
        if drift_every is not None:
            labels = (labels + t // drift_every) % n_arms
        self.labels = labels

    def __len__(self) -> int:
        return self.horizon

    def context(self, t: int) -> np.ndarray:
        return self.X[self.indices[t]].astype(self.dtype)

    def label(self, t: int) -> int:
        return int(self.labels[t])

    def reward(self, t: int, arm: int) -> float:
        return float(arm == self.labels[t])

    def drift_steps(self) -> list[int]:
        """Steps at which a new label rotation takes effect."""
        if self.drift_every is None:
            return []
        return list(range(self.drift_every, self.horizon, self.drift_every))

    def __iter__(self):
        X, idx, labels, dtype = self.X, self.indices, self.labels, self.dtype
        for t in range(self.horizon):
            yield t, X[idx[t]].astype(dtype), int(labels[t])
