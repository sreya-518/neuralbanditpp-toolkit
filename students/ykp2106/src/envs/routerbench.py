"""RouterBench routing replay: one prompt per step, only the chosen LLM's outcome is revealed (EXTENSION X9, X10, X12)."""
from __future__ import annotations

import numpy as np

from src.envs.routerbench_data import RouterBenchData
from src.envs.routerbench_features import RoutingFeatures

MODES = ("iid", "shift")


def shift_groups(data: RouterBenchData) -> tuple[frozenset[int], frozenset[int]]:
    """Split categories into two groups of near-equal row count (greedy by size desc); A gets the first."""
    n_cat = len(data.category_names)
    sizes = np.bincount(np.asarray(data.category, dtype=np.int64), minlength=n_cat)
    groups: tuple[set[int], set[int]] = (set(), set())
    totals = [0, 0]
    for c in sorted(range(n_cat), key=lambda c: (-int(sizes[c]), c)):
        g = 0 if totals[0] <= totals[1] else 1
        groups[g].add(c)
        totals[g] += int(sizes[c])
    return frozenset(groups[0]), frozenset(groups[1])


class RoutingStream:
    """Single pass over the prompts in a seeded order; arms are ordered cheapest -> most expensive."""

    def __init__(self, data: RouterBenchData, features: RoutingFeatures, arms: tuple[str, ...],
                 rng: np.random.Generator, mode: str = "iid", shift_frac: float = 0.8) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        cols = [data.models.index(a) for a in arms]  # ValueError on unknown arm
        mean_cost = data.cost[:, cols].mean(axis=0)
        ranked = np.argsort(mean_cost, kind="stable")
        self.arms = tuple(arms[i] for i in ranked)
        self.arm_idx = tuple(cols[i] for i in ranked)
        self.data, self.features, self.mode = data, features, mode
        self.n_actions = len(self.arms)
        self.dim = int(features.dim)
        self.n = len(data.prompts)
        self.cost_scale = float(mean_cost.max())  # normalizes reported cost and B; never seen by policies
        self.achieved_first_half_frac: float | None = None
        if mode == "iid":
            self.order = rng.permutation(self.n)
        else:
            self.order = self._shift_order(rng, shift_frac)

    def _shift_order(self, rng: np.random.Generator, shift_frac: float) -> np.ndarray:
        ga, _ = shift_groups(self.data)
        in_a = np.isin(self.data.category, sorted(ga))
        a_rows = np.flatnonzero(in_a)
        b_rows = np.flatnonzero(~in_a)
        a_rows = a_rows[rng.permutation(len(a_rows))]
        b_rows = b_rows[rng.permutation(len(b_rows))]
        h = self.n // 2
        n_a = min(int(round(shift_frac * h)), len(a_rows))
        n_b = h - n_a
        if n_b > len(b_rows):  # group B too small to fill the rest of the half
            n_b = len(b_rows)
            n_a = h - n_b
        first = np.concatenate([a_rows[:n_a], b_rows[:n_b]])
        first = first[rng.permutation(len(first))]
        rest = np.concatenate([a_rows[n_a:], b_rows[n_b:]])
        rest = rest[rng.permutation(len(rest))]
        self.achieved_first_half_frac = float(n_a / h) if h else 0.0
        return np.concatenate([first, rest])

    def _row(self, t: int) -> int:
        if not 0 <= t < self.n:
            raise IndexError(f"step {t} outside stream of length {self.n}")
        return int(self.order[t])

    def context(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        r = self._row(t)
        return self.features.active[r].copy(), self.features.X[r].astype(np.float64)

    def reward(self, t: int, action: int) -> int:
        return int(self.data.correct[self._row(t), self.arm_idx[action]])

    def cost(self, t: int, action: int) -> float:
        return float(self.data.cost[self._row(t), self.arm_idx[action]])

    def correct_all(self, t: int) -> np.ndarray:
        return self.data.correct[self._row(t), list(self.arm_idx)].astype(np.uint8)

    def cost_all(self, t: int) -> np.ndarray:
        return self.data.cost[self._row(t), list(self.arm_idx)].astype(np.float64)


def make_routing_stream(mode: str, data: RouterBenchData, features: RoutingFeatures, arms: tuple[str, ...],
                        rng: np.random.Generator, shift_frac: float = 0.8) -> RoutingStream:
    return RoutingStream(data, features, arms, rng, mode=mode, shift_frac=shift_frac)


def budget_target(stream: RoutingStream, q: float) -> float:
    """Normalized budget: c_cheap + q (c_exp - c_cheap), using each arm's mean cost over the stream / cost_scale."""
    cbar = stream.data.cost[:, list(stream.arm_idx)].mean(axis=0) / stream.cost_scale
    lo, hi = float(cbar.min()), float(cbar.max())
    return lo + q * (hi - lo)
