"""Summary statistics for experiment logs.

All functions take the per-seed logs produced by :mod:`ncb.runner`:
``cum_reward`` has shape ``(n_seeds, L)`` with one entry every ``log_every`` rounds.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

# Best accuracy any deterministic policy can reach on the 94-bit Covertype encoding
# (majority class of every distinct encoded context; see data.lookup_table_accuracy).
# Allesiardo et al. (2014) measure regret against "an offline algorithm fitting the
# data with 93% of classification"; this ceiling is 93.35%.
COVTYPE_REFERENCE_ACCURACY = 0.9334592056618451


def block_accuracy(cum_reward: np.ndarray, log_every: int) -> np.ndarray:
    """Average reward inside each logging block, shape (n_seeds, L)."""
    cum_reward = np.atleast_2d(cum_reward)
    first = cum_reward[:, :1]
    return np.concatenate([first, np.diff(cum_reward, axis=1)], axis=1) / log_every


def window_accuracy(cum_reward: np.ndarray, log_every: int, t0: int, t1: int) -> np.ndarray:
    """Average reward over rounds ``(t0, t1]`` for each seed (``t0``, ``t1`` multiples of ``log_every``)."""
    cum_reward = np.atleast_2d(cum_reward)
    i0, i1 = t0 // log_every, t1 // log_every
    lo = cum_reward[:, i0 - 1] if i0 > 0 else 0.0
    return (cum_reward[:, i1 - 1] - lo) / (t1 - t0)


def last_window_accuracy(cum_reward: np.ndarray, log_every: int, window: int = 100_000) -> np.ndarray:
    """Average reward over the last ``window`` rounds (the paper's 'classification rate')."""
    horizon = np.atleast_2d(cum_reward).shape[1] * log_every
    return window_accuracy(cum_reward, log_every, horizon - window, horizon)


def regret_curve(cum_reward: np.ndarray, log_every: int, reference: float = 1.0) -> np.ndarray:
    """Cumulative regret against a policy with average reward ``reference``, shape (n_seeds, L)."""
    cum_reward = np.atleast_2d(cum_reward)
    t = log_every * np.arange(1, cum_reward.shape[1] + 1)
    return reference * t[None, :] - cum_reward


def final_regret(cum_reward: np.ndarray, log_every: int, reference: float = 1.0) -> np.ndarray:
    return regret_curve(cum_reward, log_every, reference)[:, -1]


def mean_ci(x: np.ndarray, level: float = 0.95):
    """Mean and half-width of the Student-t confidence interval across seeds."""
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    m = x.mean(axis=0)
    if n < 2:
        return m, np.zeros_like(m)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(axis=0, ddof=1) / np.sqrt(n)
    return m, half


def paired_comparison(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired comparison of two methods run on the same seeds (lower is better for regret).

    Returns the mean difference ``a - b``, its 95% confidence half-width, the paired
    t-test p-value, the Wilcoxon signed-rank p-value and the number of seeds on
    which ``a < b``.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    m, half = mean_ci(d)
    out = dict(mean_diff=float(m), ci95=float(half), n=int(d.size), wins=int((d < 0).sum()))
    if d.size >= 2 and np.any(d != 0):
        out["p_ttest"] = float(stats.ttest_rel(a, b).pvalue)
        try:
            out["p_wilcoxon"] = float(stats.wilcoxon(a, b).pvalue)
        except ValueError:
            out["p_wilcoxon"] = float("nan")
    else:
        out["p_ttest"] = float("nan")
        out["p_wilcoxon"] = float("nan")
    return out


def recovery_time(cum_reward: np.ndarray, log_every: int, drift_round: int, period: int,
                  fraction: float = 0.95, pre_window: int = 100_000) -> np.ndarray:
    """Rounds after a drift until block accuracy first returns to ``fraction`` of the pre-drift level.

    Pre-drift level: average reward over the ``pre_window`` rounds before ``drift_round``.
    Returns ``period`` for seeds that do not recover before the next drift.
    """
    acc = block_accuracy(cum_reward, log_every)
    i_d = drift_round // log_every
    pre = acc[:, i_d - pre_window // log_every:i_d].mean(axis=1)
    out = np.full(acc.shape[0], float(period))
    n_blocks = period // log_every
    for s in range(acc.shape[0]):
        seg = acc[s, i_d:i_d + n_blocks]
        ok = np.nonzero(seg >= fraction * pre[s])[0]
        if ok.size:
            out[s] = float((ok[0] + 1) * log_every)
    return out
