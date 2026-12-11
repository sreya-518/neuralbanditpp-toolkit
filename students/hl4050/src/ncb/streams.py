"""Recurrent Covertype streams and exact event-aligned reward summaries."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Stream:
    starts: np.ndarray
    regimes: np.ndarray
    permutations: np.ndarray
    swapped: np.ndarray
    max_segments: int


def make_stream(name, seed, horizon, arms=7, period=500_000, span=(70_000, 130_000)):
    if name not in ("C0", "C1", "C2", "C3", "C4"):
        raise ValueError(f"unknown stream {name!r}")
    if horizon < 1 or arms < 2 or span[0] < 1 or span[1] < span[0] or period < 1:
        raise ValueError("invalid horizon, arm count or segment length")
    rng = np.random.default_rng(40_000 + seed)
    cycle = list(range(arms)) if name in ("C1","C2") else [0, 3] if name == "C3" else [0, 2, 4]
    perms = {r: (np.arange(arms) + r) % arms for r in cycle}
    seen = set()
    starts, regimes, permutations, swaps = [], [], [], []
    t = 0
    while t < horizon:
        r = cycle[len(starts) % len(cycle)]
        swapped = np.zeros(arms, dtype=bool)
        if name == "C4" and r in seen:
            a,b = rng.choice(np.delete(np.arange(arms), 1), 2, replace=False)
            perms[r][[a,b]] = perms[r][[b,a]]
            swapped[[a,b]] = True
        seen.add(r)
        starts.append(t)
        regimes.append(r)
        permutations.append(perms[r].copy())
        swaps.append(swapped)
        if name == "C0":
            break
        t += period if name == "C1" else int(rng.integers(span[0], span[1] + 1))
    minimum = horizon if name == "C0" else period if name == "C1" else span[0]
    return Stream(np.array(starts), np.array(regimes), np.array(permutations),
                  np.array(swaps), (horizon + minimum - 1) // minimum)


def materialize(stream, labels, start, horizon):
    targets = np.empty(horizon, dtype=np.int8)
    affected = np.full(stream.max_segments, np.nan)
    for i, (left,right) in enumerate(zip(stream.starts, [*stream.starts[1:],horizon])):
        y = labels[(start + np.arange(left, right)) % len(labels)]
        targets[left:right] = stream.permutations[i, y]
        affected[i] = stream.swapped[i, y].mean()
    return targets, affected


def summarize(stream, rewards, affected):
    """Exact totals even if segment boundaries fall between regular logging points."""
    n = stream.max_segments
    starts = np.full(n, -1)
    ends = np.full(n, -1)
    regime = np.full(n, -1)
    visit = np.zeros(n, dtype=int)
    sums = np.zeros(n)
    accuracy = np.full((n, 40), np.nan)
    perms = np.full((n,stream.permutations.shape[1]), -1)
    counts = {}
    for i, (left,right) in enumerate(zip(stream.starts,[*stream.starts[1:],len(rewards)])):
        starts[i], ends[i] = left, right
        regime[i] = r = stream.regimes[i]
        visit[i] = counts[r] = counts.get(r, 0) + 1
        sums[i] = rewards[left:right].sum()
        perms[i] = stream.permutations[i]
        if visit[i] > 1:
            for j in range(40):
                pos = left + (j - 10) * 1000
                if pos >= 0 and pos + 1000 <= len(rewards):
                    accuracy[i,j] = rewards[pos:pos+1000].mean()
    return dict(seg_start=starts, seg_end=ends, seg_regime=regime, seg_visit=visit,
                seg_reward=sums, seg_permutation=perms, affected_share=affected,
                return_accuracy=accuracy)
