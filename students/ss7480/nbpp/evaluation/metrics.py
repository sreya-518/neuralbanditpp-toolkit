"""the paper's metrics. all take the per-round 0/1 `correct` array."""
import numpy as np


def window_accuracy(correct: np.ndarray, window: int = 10_000) -> np.ndarray:
    """trailing-window accuracy; entry t averages the last `window` rounds up to and including t."""
    c = np.concatenate([[0.0], np.cumsum(correct, dtype=np.float64)])
    t = np.arange(1, len(correct) + 1)
    lo = np.maximum(t - window, 0)
    return (c[t] - c[lo]) / (t - lo)


def post_drift_regret_area(correct, drift_times, horizon=100_000, window=10_000) -> float:
    """primary metric: sum over (t_d, t_d + horizon] of (1 - window accuracy), averaged over drifts.

    drifts whose horizon runs past the end of the run are skipped rather than truncated.
    """
    acc = window_accuracy(correct, window)
    areas = [np.sum(1.0 - acc[td:td + horizon]) for td in drift_times if td + horizon <= len(correct)]
    return float(np.mean(areas)) if areas else float("nan")


def adaptation_time(correct, drift_time, window=10_000, plateau=50_000, tol=0.02) -> float:
    """rounds after a drift until window accuracy is back within `tol` of the pre-drift plateau.

    the first `window` rounds after the drift are not eligible: until then the window still holds
    pre-drift rounds, and would report an instant recovery that did not happen.
    """
    acc = window_accuracy(correct, window)
    target = np.mean(correct[max(drift_time - plateau, 0):drift_time]) - tol
    start = drift_time + window
    hit = np.nonzero(acc[start:] >= target)[0]
    return float(start + hit[0] - drift_time) if len(hit) else float("inf")


def cumulative_regret(correct: np.ndarray, oracle_accuracy: float = 1.0) -> np.ndarray:
    """regret against an oracle with the given accuracy (1.0 = the true label every round)."""
    return np.cumsum(oracle_accuracy - correct.astype(np.float64))


def stationary_accuracy(correct: np.ndarray, last: int = 100_000) -> float:
    return float(np.mean(correct[-last:]))
