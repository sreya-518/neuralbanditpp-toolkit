"""Online evaluation loops: the policy sees a context, picks an arm, and only
that arm's reward is revealed."""
from __future__ import annotations

import numpy as np

from ..envs.routing import C_MAX, utilities


def run_covertype(policy, idx, y, T, start, drift_every=0, bin_size=1000, n_arms=7):
    """Stream the (looped) dataset from ``start``; returns hits per bin."""
    N = len(y)
    labels = y.tolist()
    hits = np.zeros(-(-T // bin_size))
    select, update = policy.select, policy.update
    for t in range(T):
        i = (start + t) % N
        x = idx[i]
        label = labels[i]
        if drift_every:
            label = (label + t // drift_every) % n_arms
        k = select(x)
        r = 1.0 if k == label else 0.0
        update(x, k, r)
        hits[t // bin_size] += r
    return hits


def run_routing(policy, data, sc, lam, c_max=C_MAX):
    """Route every prompt of scenario ``sc``; returns per-round records."""
    U, Q, usd, avail = utilities(data, sc, lam, c_max)
    T, K = U.shape
    X = data.X[sc.order]
    offset, scale = lam * c_max, 1.0 + lam * c_max
    arms = np.empty(T, dtype=np.int16)
    prices = np.ones(K)
    if hasattr(policy, "set_prices"):
        policy.set_prices(prices)
    for t in range(T):
        if t == sc.arrival_t:
            policy.add_arm()
        if t == sc.price_t:
            prices[sc.price_arm] = sc.price_factor
            if hasattr(policy, "set_prices"):
                policy.set_prices(prices)
        x = X[t]
        k = policy.select(x)
        policy.update(x, k, (U[t, k] + offset) / scale)
        arms[t] = k
    rows = np.arange(T)
    best = np.where(avail, U, -np.inf).max(axis=1)
    return {"arm": arms, "util": U[rows, arms], "best": best,
            "quality": Q[rows, arms], "cost": usd[rows, arms]}
