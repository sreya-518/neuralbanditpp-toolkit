"""Contextual-bandit data stream over Forest Cover Type (Allesiardo et al., 2014, Section 5).

* The dataset is shuffled once (``shuffle_seed``) and played **in a loop**.
* Each run starts at a random position (drawn from the run ``seed``).
* Actions are the K = 7 classes; reward = 1 if the chosen action equals the (possibly drifted) label.
* Non-stationarity (paper): every ``drift_every`` steps the classes are swapped along a circular
  cycle 1->2, 2->3, ..., 7->1. After d drifts, a context whose true class is c rewards action (c + d) mod K.
* Extra drift settings that mimic advertising seasonality (our extension, not in the paper):
  - ``permutation``: a random relabeling of all classes at each drift;
  - ``partial``: only ``partial_k`` randomly chosen actions rotate among themselves (e.g. one ad tanks while
    the others keep working);
  - ``recurring``: the rules alternate between two fixed states A, B, A, B, ... (seasons that come back);
  - ``transition > 0`` (any drift type): a gradual change. During the ``transition`` steps after a drift point,
    each step follows the new rules with probability rising linearly from 0 to 1, otherwise the old rules.

Because the label sequence never depends on the agent's actions, the whole stream can be materialized
up front as two arrays (row index into the dataset, rewarded action). The online algorithms (numba
loops) consume these arrays directly; ``iterate()`` gives a step-by-step view for Python agents.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import CovtypeData

DRIFT_TYPES = ("none", "cycle", "permutation", "partial", "recurring")


@dataclass
class StreamConfig:
    T: int = 2_500_000
    seed: int = 0  # per-run seed: random start position (and random permutations)
    shuffle_seed: int = 0  # dataset-level shuffle, shared by all runs (paper: "it is shuffled")
    drift_every: int | None = None  # paper's non-stationary setting: 500_000
    drift_type: str = "cycle"  # "cycle" (paper) | "permutation" | "partial" | "recurring" (see module docstring)
    reshuffle_each_pass: bool = False  # paper does not reshuffle; option for robustness checks
    transition: int = 0  # > 0: gradual drift over this many steps after each drift point
    partial_k: int = 3  # number of actions that rotate at each drift (drift_type="partial")

    def __post_init__(self):
        if self.drift_type not in DRIFT_TYPES:
            raise ValueError(f"drift_type must be one of {DRIFT_TYPES}")
        if self.drift_every is not None and self.drift_every <= 0:
            raise ValueError("drift_every must be positive or None")
        if self.transition < 0 or (self.drift_every is not None and self.transition > self.drift_every):
            raise ValueError("transition must be between 0 and drift_every")


@dataclass
class Stream:
    rows: np.ndarray  # (T,) int32 index into the dataset arrays
    labels: np.ndarray  # (T,) int8 action that yields reward 1 at step t (after drift)
    true_labels: np.ndarray  # (T,) int8 original class of the row
    drift_points: np.ndarray  # steps t at which a new concept starts
    label_maps: list[np.ndarray] = field(default_factory=list)  # label_maps[d][c] = rewarded action
    transition: int = 0  # length of the gradual change after each drift point (0 = abrupt)

    @property
    def T(self) -> int:
        return len(self.rows)


def make_stream(data: CovtypeData, cfg: StreamConfig) -> Stream:
    n, K = data.n, data.k
    order = np.random.default_rng(cfg.shuffle_seed).permutation(n)
    rng = np.random.default_rng(cfg.seed)
    start = int(rng.integers(n))

    if cfg.reshuffle_each_pass:
        n_pass = (start + cfg.T) // n + 1
        perms = [order] + [rng.permutation(n) for _ in range(n_pass - 1)]
        rows = np.concatenate(perms)[start : start + cfg.T]
    else:
        rows = order[(start + np.arange(cfg.T)) % n]
    rows = rows.astype(np.int32)
    true_labels = data.y[rows]

    if cfg.drift_every is None or cfg.drift_type == "none":
        maps = [np.arange(K, dtype=np.int8)]
        drift_points = np.array([], dtype=np.int64)
        concept = np.zeros(cfg.T, dtype=np.int64)
    else:
        drift_points = np.arange(cfg.drift_every, cfg.T, cfg.drift_every, dtype=np.int64)
        n_concepts = len(drift_points) + 1
        identity = np.arange(K, dtype=np.int8)
        if cfg.drift_type == "cycle":
            maps = [((np.arange(K) + d) % K).astype(np.int8) for d in range(n_concepts)]
        elif cfg.drift_type == "permutation":  # random permutation per concept (first concept = identity)
            maps = [identity]
            for _ in range(n_concepts - 1):
                maps.append(rng.permutation(K).astype(np.int8))
        elif cfg.drift_type == "partial":  # rotate partial_k random actions; the others keep their meaning
            maps = [identity]
            for _ in range(n_concepts - 1):
                chosen = rng.choice(K, size=cfg.partial_k, replace=False)
                rot = np.arange(K)
                rot[chosen] = np.roll(chosen, 1)
                maps.append(rot[maps[-1]].astype(np.int8))
        else:  # recurring: A, B, A, B, ... with B = the paper's one-step cycle
            b = ((np.arange(K) + 1) % K).astype(np.int8)
            maps = [identity if d % 2 == 0 else b for d in range(n_concepts)]
        concept = np.arange(cfg.T) // cfg.drift_every
        if cfg.transition > 0:  # gradual: mix old and new rules during the transition window
            u = rng.random(cfg.T)
            since = np.arange(cfg.T) - concept * cfg.drift_every  # steps since the last drift point
            in_trans = (concept > 0) & (since < cfg.transition)
            use_old = in_trans & (u >= since / cfg.transition)
            concept = concept - use_old.astype(np.int64)

    map_table = np.stack(maps)  # (n_concepts, K)
    labels = map_table[concept, true_labels].astype(np.int8)
    return Stream(rows, labels, true_labels, drift_points, maps, transition=cfg.transition)


def iterate(data: CovtypeData, stream: Stream):
    """Step-by-step view: yields (t, context_vector, rewarded_action). reward = int(action == label)."""
    for t in range(stream.T):
        r = stream.rows[t]
        yield t, data.X[r], int(stream.labels[t])
