"""Metrics from per-block correct counts (one block = 1,000 rounds)."""
import numpy as np
from scipy import stats

BLOCK = 1000
WINDOW = 10_000


def accuracy(correct, start, stop, block=BLOCK):
    """Accuracy over rounds [start, stop); both must be multiples of `block`."""
    return correct[start // block:stop // block].sum() / (stop - start)


def last_accuracy(correct, n=100_000, block=BLOCK):
    return correct[-(n // block):].sum() / n


def oracle_regret(correct, block=BLOCK):
    """Cumulative oracle regret, the sum of (1 - r), at the end of each block."""
    return np.cumsum(block - np.asarray(correct, dtype=np.int64))


def reference_regret(correct, reference=0.93, block=BLOCK):
    """Cumulative 93%-reference regret, the sum of (0.93 - r), at the end of each block."""
    return np.cumsum(reference * block - np.asarray(correct, dtype=float))


def window_regret(correct, start, stop, block=BLOCK):
    """Oracle regret accumulated over rounds [start, stop)."""
    return (stop - start) - int(correct[start // block:stop // block].sum())


def excess_regret(drift_correct, stationary_correct, start, stop, block=BLOCK):
    """Excess drift regret (DEVIATIONS entry 46): the drift run's oracle regret over rounds [start, stop) minus
    that of the same seed's stationary run over the same rounds."""
    return window_regret(drift_correct, start, stop, block) - window_regret(stationary_correct, start, stop, block)


def _window_counts(correct, window, block):
    """Correct counts over the trailing window, for the blocks ending at index window/block - 1 onward."""
    c = np.concatenate([[0], np.cumsum(correct, dtype=np.int64)])
    w = window // block
    return c[w:] - c[:-w]


def moving_accuracy(correct, window=WINDOW, block=BLOCK):
    """Accuracy over the trailing `window` rounds at the end of each block (NaN before a full window)."""
    ma = np.full(len(correct), np.nan)
    ma[window // block - 1:] = _window_counts(correct, window, block) / window
    return ma


def drift_recovery(correct, drift, window=WINDOW, tol=0.02, limit=500_000, block=BLOCK, start=None):
    """Rounds after `start` (default: `drift`) until the moving accuracy is back within `tol` of its pre-drift level.

    The pre-drift level is the accuracy over the `window` rounds before the drift. Only windows
    lying entirely after `start` count, so the minimum is `window`; inf means not recovered
    within `limit` rounds of `start`. A gradual drift starts at `drift` and ends at `start`.
    """
    start = drift if start is None else start
    pre = int(correct[(drift - window) // block:drift // block].sum())
    counts = _window_counts(correct, window, block)
    w = window // block
    first = start // block
    last = min(len(correct), (start + limit) // block) - w + 1
    hit = np.flatnonzero(counts[first:last] >= pre - round(tol * window))
    return int(first + hit[0] + w) * block - start if hit.size else np.inf


def recovery_outcome(correct, drift, learned, window=WINDOW, block=BLOCK, start=None, limit=500_000):
    """How a run comes through a drift (DEVIATIONS entry 37): ("not learned", None) if its accuracy over the
    `window` rounds before the drift is below `learned`, else ("recovered", rounds) or ("not recovered", None).
    `start` and `limit` are as in drift_recovery."""
    pre = int(correct[(drift - window) // block:drift // block].sum())
    if pre < round(learned * window):
        return "not learned", None
    rounds = drift_recovery(correct, drift, window, limit=limit, block=block, start=start)
    return ("recovered", rounds) if np.isfinite(rounds) else ("not recovered", None)


def compare_recovery(a, b):
    """+1 if recovery outcome `a` is better than `b`, -1 if worse, 0 for a tie (DEVIATIONS entry 37).

    The faster recovery is better and any recovery beats none; two runs without a recovery time tie.
    """
    ta, tb = (o[1] if o[0] == "recovered" else np.inf for o in (a, b))
    return int(np.sign(tb - ta)) if min(ta, tb) < np.inf else 0


def collapsed(correct, drift_every=None, threshold=0.5, window=100_000, block=BLOCK):
    """Collapse diagnostic (DEVIATIONS entry 38): accuracy below `threshold` over the last `window` rounds
    or, with drift, over the `window` rounds before any drift."""
    T = len(correct) * block
    ends = [T] + (list(range(drift_every, T, drift_every)) if drift_every else [])
    return any(accuracy(correct, end - window, end, block) < threshold for end in ends)


def paired(a, b):
    """Paired differences a - b over seeds: mean, std, per-seed values, and the paired t-test p-value."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    p = stats.ttest_rel(a, b).pvalue if len(d) > 1 and np.ptp(d) > 0 else np.nan
    return {"mean": d.mean(), "std": d.std(ddof=1) if len(d) > 1 else np.nan, "diffs": d, "p": p}


def c1_criteria(c1, clip, min_favor=3):
    """The go/no-go rule of DEVIATIONS entry 20 for `NB3-clip+C1` (`c1`) against `NB3-clip` (`clip`).

    Each holds seed-aligned lists: "regret" (post-drift oracle regret), "recovery" (recovery outcomes in the
    drift setting), and "accuracy" (stationary last-100k accuracy). When every run has a recovery time, the
    recovery criterion also needs the mean paired difference in recovery time to favor C1.
    """
    regret = paired(c1["regret"], clip["regret"])
    favor = [compare_recovery(a, b) for a, b in zip(c1["recovery"], clip["recovery"])]
    recovered = [sum(o[0] == "recovered" for o in m["recovery"]) for m in (c1, clip)]
    every = recovered == [len(c1["recovery"]), len(clip["recovery"])]
    mean_ok = not every or np.mean([a[1] - b[1] for a, b in zip(c1["recovery"], clip["recovery"])]) < 0
    accuracy_diff = paired(c1["accuracy"], clip["accuracy"])
    out = {
        "regret": bool(regret["mean"] < 0 and (regret["diffs"] < 0).sum() >= min_favor),
        "recovery": bool(favor.count(1) >= min_favor and recovered[0] >= recovered[1] and mean_ok),
        "stationary": bool(accuracy_diff["mean"] >= -0.01 - 1e-12),
    }
    out["pass"] = (out["regret"] or out["recovery"]) and out["stationary"]
    return out


def drift_tuning_summary(correct, drift=500_000, block=BLOCK):
    """The three quantities of the drift-stream selection rule (DEVIATIONS entry 17)."""
    return {
        "pre_drift_accuracy": accuracy(correct, drift - 100_000, drift, block),
        "post_drift_regret": window_regret(correct, drift, drift + 250_000, block),
        "drift_recovery": drift_recovery(correct, drift, block=block),
    }


def select_drift_config(summaries):
    """DEVIATIONS entry 17. `summaries` maps a label to drift_tuning_summary(); returns a label."""
    best = max(s["pre_drift_accuracy"] for s in summaries.values())
    keep = {k: s for k, s in summaries.items() if s["pre_drift_accuracy"] >= best - 0.01 - 1e-12}
    lowest = min(s["post_drift_regret"] for s in keep.values())
    near = {k: s for k, s in keep.items() if s["post_drift_regret"] <= 1.01 * lowest + 1e-9}
    return min(near, key=lambda k: (near[k]["drift_recovery"], near[k]["post_drift_regret"]))


def select_prefix_config(regrets):
    """Lowest oracle regret over the tuning prefix; ties go to the earlier grid value."""
    return min(regrets, key=regrets.get)
