"""Evaluation metrics: regret, accuracy, and adaptation speed after concept drift.

Paper conventions: regret is measured against an offline reference with 93% accuracy, and stationary
accuracy is reported on the last 100,000 predictions.

Recovery time is our quantitative version of the paper's "stabilize after each drift":
    pre-drift level  = accuracy over the W steps just before the drift
    recovery time    = number of steps after the drift until the trailing W-step accuracy, measured on
                       post-drift data only, first gets back to (pre-drift level - tol)
Because the window must hold only post-drift data, the smallest measurable recovery time is W. A cycle
drift just relabels the classes, so the best achievable accuracy is the same before and after it, and
the pre-drift level is a fair target.
"""

from __future__ import annotations

import numpy as np

REFERENCE_ACCURACY = 0.93


def cumulative_regret(rewards, reference=REFERENCE_ACCURACY):
    r = np.asarray(rewards, dtype=np.float64)
    return reference * np.arange(1, len(r) + 1) - np.cumsum(r)


def accuracy_last(rewards, n=100_000):
    return float(np.mean(rewards[-n:]))


def rolling_accuracy(rewards, window=10_000, step=1):
    """Trailing-window accuracy; value i is the mean of rewards[(i*step)+1-window : i*step+1]."""
    c = np.concatenate([[0.0], np.cumsum(np.asarray(rewards, dtype=np.float64))])
    ends = np.arange(window, len(rewards) + 1, step)
    return ends, (c[ends] - c[ends - window]) / window


def recovery_time(rewards, drift, window=10_000, tol=0.02, horizon=None):
    """Steps after `drift` until post-drift trailing accuracy >= pre-drift accuracy - tol.

    Returns np.nan if the model never recovers within `horizon` (default: until end of rewards).
    """
    r = np.asarray(rewards, dtype=np.float64)
    if drift < window:
        raise ValueError("need at least `window` steps before the drift")
    pre = r[drift - window : drift].mean()
    end = len(r) if horizon is None else min(len(r), drift + horizon)
    seg = r[drift:end]
    if len(seg) < window:
        return np.nan
    c = np.concatenate([[0.0], np.cumsum(seg)])
    acc = (c[window:] - c[:-window]) / window  # acc[i] = mean(seg[i : i+window])
    hit = np.nonzero(acc >= pre - tol)[0]
    return float(hit[0] + window) if len(hit) else np.nan


def post_drift_loss(rewards, drift, horizon=100_000, window=10_000):
    """Reward lost in the `horizon` steps after a drift, relative to the pre-drift accuracy level."""
    r = np.asarray(rewards, dtype=np.float64)
    pre = r[drift - window : drift].mean()
    seg = r[drift : drift + horizon]
    return float(pre * len(seg) - seg.sum())


def drift_summary(rewards, drift_points, window=10_000, tol=0.02, horizon=100_000):
    """One row per drift: pre-drift accuracy, recovery time, post-drift loss, accuracy dip."""
    rows = []
    r = np.asarray(rewards, dtype=np.float64)
    for i, d in enumerate(drift_points):
        nxt = drift_points[i + 1] if i + 1 < len(drift_points) else len(r)
        seg = r[d:nxt]
        rows.append({
            "drift": int(d),
            "pre_acc": float(r[d - window : d].mean()),
            "first_window_acc": float(seg[:window].mean()),
            "recovery_steps": recovery_time(r, d, window, tol, horizon=nxt - d),
            "post_drift_loss": post_drift_loss(r, d, horizon, window),
        })
    return rows
