"""Contextual-bandit simulator over a full-information dataset."""
import numpy as np

from nb.data.covtype import N_CLASSES

DRIFT_KINDS = ("shift", "gradual", "permutation")


def seed_rngs(seed):
    """Independent (data, algorithm) generators, so every algorithm sees the same stream for a seed."""
    data_ss, algo_ss = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(data_ss), np.random.default_rng(algo_ss)


class BanditEnv:
    """The dataset is shuffled once per seed and played in a loop from a random start.

    With drift_every = D, the label c of round t becomes (c + t // D) mod K (kind "shift"). The other kinds
    (DEVIATIONS entry 44) keep the drift points but change how labels move:
    - "gradual": each shift phases in over `transition` rounds; a round's label takes the new shift with
      probability rising linearly from 0 to 1;
    - "permutation": at each drift point, labels are remapped by a fresh random permutation of the K classes.
    Their random draws come after the stream's, so the contexts are the same for every kind.
    Only the played arm's reward is revealed, through `reward`.
    """

    def __init__(self, active, labels, seed, T, drift_every=None, n_classes=N_CLASSES, kind="shift",
                 transition=None):
        if kind not in DRIFT_KINDS:
            raise ValueError(f"unknown drift kind {kind!r}")
        data_rng, _ = seed_rngs(seed)
        n = len(labels)
        perm = data_rng.permutation(n)
        start = data_rng.integers(n)
        self.rows = perm[(start + np.arange(T)) % n]
        self.active = np.ascontiguousarray(active, dtype=np.intp)
        labels = labels[self.rows].astype(np.int64)
        t = np.arange(T)
        if not drift_every or kind == "shift":
            shift = t // drift_every if drift_every else 0
            self.labels = (labels + shift) % n_classes
        elif kind == "gradual":
            segment = t // drift_every
            old = data_rng.random(T) >= np.minimum(1.0, (t % drift_every) / transition)
            self.labels = (labels + segment - ((segment > 0) & old)) % n_classes
        else:
            maps = [np.arange(n_classes)] + [data_rng.permutation(n_classes) for _ in range((T - 1) // drift_every)]
            self.labels = np.array(maps)[t // drift_every, labels]
        self.T = T
        self.n_arms = n_classes
        self.drifts = list(range(drift_every, T, drift_every)) if drift_every else []

    def context(self, t):
        return self.active[self.rows[t]]

    def reward(self, t, arm):
        return float(arm == self.labels[t])
