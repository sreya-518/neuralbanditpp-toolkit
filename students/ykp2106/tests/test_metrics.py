import numpy as np
from scipy import stats

from src.metrics import mean_ci95, stabilization_time


def _curve(recover: bool) -> np.ndarray:
    """Accuracy 0.8 for 50k steps, drift at 100k, 0.0 for 20k, then 0.8 (or 0.0 forever)."""
    ok = (np.arange(100_000) % 5 != 0).astype(np.uint8)  # exactly 0.8 on every 5-aligned window
    return np.r_[np.zeros(50_000, np.uint8), ok[:50_000], np.zeros(20_000, np.uint8),
                 ok if recover else np.zeros(100_000, np.uint8)]


def test_mean_ci95():
    m, h = mean_ci95([1, 2, 3])
    assert m == 2.0 and np.isclose(h, stats.t.ppf(0.975, 2) / np.sqrt(3))


def test_stabilization_time_recovers():
    s = stabilization_time(_curve(True), drift_t=100_000, window=10_000, tol=0.0)
    assert s is not None and 20_000 <= s <= 70_000


def test_stabilization_time_never_recovers():
    assert stabilization_time(_curve(False), drift_t=100_000, window=10_000, tol=0.0) is None


def test_stabilization_time_accepts_float_curves():
    assert stabilization_time(_curve(True).astype(np.float64), drift_t=100_000, window=10_000, tol=0.0) is not None


def test_mean_ci95_single_value_no_warning():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m, h = mean_ci95([0.5])
    assert m == 0.5 and np.isnan(h)
