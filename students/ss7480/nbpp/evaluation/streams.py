"""the bandit streams: a labelled dataset played in a loop, with four drift regimes.

regimes:
  r0  paper protocol: reward 1[correct], circular shift of all classes every `period`
  r1  r0 plus the reward flipped with probability `noise`
  r2  gradual drift: the new labelling applies to a growing fraction of rounds over `ramp`
  r3  partial drift: two classes swap every `period`, the rest stay. `pair` fixes which two
      (the swap then toggles on and off); without it a seeded pair is drawn at each drift
"""
from dataclasses import dataclass

import numpy as np

## the paper's benchmark is 54 raw columns: the first 10 are continuous, the other 44 are 0/1
N_CONTINUOUS = 10
N_BINS = 5

DEFAULTS = {
    "r0": {"period": 500_000, "noise": 0.0, "ramp": 0},
    "r1": {"period": 500_000, "noise": 0.1, "ramp": 0},
    "r2": {"period": 500_000, "noise": 0.0, "ramp": 100_000},
    "r3": {"period": 300_000, "noise": 0.0, "ramp": 0},
}


def load_covertype(data_home: str = "data"):
    """uci forest cover type: X (581012, 54) float, y (581012,) in 0..6."""
    from sklearn.datasets import fetch_covtype

    d = fetch_covtype(data_home=data_home)
    return d.data.astype(np.float32), (d.target - 1).astype(np.int64)


def encode_bins94(X: np.ndarray) -> np.ndarray:
    """the paper's context: each continuous column into 5 equal-frequency one-hot bins, 50 + 44 = 94.

    the exact bin edges of the 2014 run are not published; these are the quantile edges of the
    full dataset (one of the paper's pinned choices).
    """
    parts = []
    for j in range(N_CONTINUOUS):
        col = X[:, j]
        edges = np.quantile(col, np.linspace(0, 1, N_BINS + 1)[1:-1])
        idx = np.searchsorted(edges, col, side="right")
        parts.append(np.eye(N_BINS, dtype=np.float32)[idx])
    parts.append(X[:, N_CONTINUOUS:].astype(np.float32))
    return np.concatenate(parts, axis=1)


def make_synthetic(n: int = 5000, n_features: int = 20, n_actions: int = 7, seed: int = 0):
    """a small linearly separable dataset, for tests and for cross-checking the linear baselines."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features)).astype(np.float32)
    W = rng.normal(size=(n_features, n_actions))
    return X, np.argmax(X @ W, axis=1).astype(np.int64)


@dataclass
class Round:
    t: int
    context: np.ndarray
    label: int  # the correct action this round, after drift


class Stream:
    """one seeded pass order + drift schedule.

    everything random here comes from the stream's own seed, so two policies run on the same
    (regime, seed) see the same contexts, the same drift times and the same reward noise.
    """

    def __init__(self, X, y, regime="r0", seed=0, period=None, noise=None, ramp=None, n_actions=None, pair=None):
        if regime not in DEFAULTS:
            raise ValueError(f"unknown regime {regime!r}, expected one of {sorted(DEFAULTS)}")
        d = DEFAULTS[regime]
        self.X, self.y = X, y
        self.regime = regime
        self.seed = seed
        self.period = d["period"] if period is None else period
        self.noise = d["noise"] if noise is None else noise
        self.ramp = d["ramp"] if ramp is None else ramp
        self.n_actions = int(y.max()) + 1 if n_actions is None else n_actions
        self.n_features = X.shape[1]
        self.pair = pair
        self.order = np.random.default_rng(seed).permutation(len(y))
        self._perms = [np.arange(self.n_actions)]

    def _perm(self, k: int) -> np.ndarray:
        """the label mapping in force after k drifts."""
        while len(self._perms) <= k:
            prev, i = self._perms[-1], len(self._perms)
            if self.regime == "r3":
                # a seeded pair per drift, so most of what the committee knows stays right
                a, b = self.pair or np.random.default_rng((self.seed, 3, i)).choice(self.n_actions, 2, replace=False)
                swap = np.arange(self.n_actions)
                swap[a], swap[b] = b, a
                self._perms.append(swap[prev])
            else:
                self._perms.append((prev + 1) % self.n_actions)
        return self._perms[k]

    def drift_times(self, n_rounds: int) -> list[int]:
        return list(range(self.period, n_rounds, self.period))

    def rounds(self, n_rounds: int):
        mix = np.random.default_rng((self.seed, 1))
        for t in range(n_rounds):
            i = self.order[t % len(self.order)]
            k = t // self.period
            since = t - k * self.period
            if k > 0 and since < self.ramp and mix.random() >= since / self.ramp:
                # still inside the ramp: this round keeps the old labelling
                k -= 1
            yield Round(t, self.X[i], int(self._perm(k)[self.y[i]]))

    def reward_noise(self, n_rounds: int) -> np.ndarray:
        """which rounds get their reward flipped, drawn up front so it does not depend on the policy."""
        return np.random.default_rng((self.seed, 2)).random(n_rounds) < self.noise
