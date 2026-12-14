"""Evaluation metrics over per-step reward arrays."""
import numpy as np
from scipy import stats

OFFLINE_ACCURACY = 0.93  # offline-classifier accuracy used as the regret baseline (paper Sec. 4)


def cumulative_regret(rewards: np.ndarray, offline_accuracy: float = OFFLINE_ACCURACY) -> np.ndarray:
    """Cumulative regret vs a fixed-accuracy offline classifier: sum_t (acc - r_t)."""
    return np.cumsum(offline_accuracy - np.asarray(rewards, dtype=np.float64))


def last_window_accuracy(rewards: np.ndarray, window: int = 100_000) -> float:
    """Mean reward over the last `window` steps (whole run if shorter)."""
    return float(np.mean(rewards[-window:]))


def mean_ci95(values) -> tuple[float, float]:
    """Mean and 95% confidence half-width using the Student t distribution."""
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    if n < 2:
        return float(v.mean()), float("nan")
    half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return float(v.mean()), float(half)


def stabilization_time(rewards: np.ndarray, drift_t: int, window: int = 50_000, tol: float = 0.02) -> int | None:
    """Smallest offset s >= 0 after `drift_t` whose next-`window` mean reaches pre-drift level - tol."""
    r = np.asarray(rewards, dtype=np.float64)
    level = r[drift_t - window:drift_t].mean()
    c = np.concatenate([[0.0], np.cumsum(r)])
    starts = np.arange(drift_t, len(r) - window + 1)
    if starts.size == 0:
        return None
    means = (c[starts + window] - c[starts]) / window
    ok = np.flatnonzero(means >= level - tol)
    return int(ok[0]) if ok.size else None
