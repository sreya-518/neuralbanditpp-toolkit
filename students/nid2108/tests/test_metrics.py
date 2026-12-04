import numpy as np
import pytest

from nbandit.metrics import accuracy_last, cumulative_regret, drift_summary, recovery_time, rolling_accuracy


def test_regret_and_accuracy():
    r = np.array([1, 0, 1, 1])
    assert np.allclose(cumulative_regret(r, 1.0), [0, 1, 1, 1])
    assert accuracy_last(r, 2) == 1.0
    ends, acc = rolling_accuracy(r, window=2)
    assert ends.tolist() == [2, 3, 4] and np.allclose(acc, [0.5, 0.5, 1.0])


def test_recovery_time_synthetic():
    rng = np.random.default_rng(0)
    pre = (rng.random(50_000) < 0.8).astype(np.int8)
    dip = (rng.random(30_000) < 0.2).astype(np.int8)
    post = (rng.random(70_000) < 0.8).astype(np.int8)
    r = np.concatenate([pre, dip, post])
    rt = recovery_time(r, 50_000, window=5_000, tol=0.02)
    # recovers once the 5k window is mostly past the 30k dip
    assert 30_000 < rt < 35_500
    never = np.concatenate([pre, dip, dip])
    assert np.isnan(recovery_time(never, 50_000, window=5_000))
    rows = drift_summary(r, [50_000], window=5_000)
    assert rows[0]["pre_acc"] == pytest.approx(0.8, abs=0.02)
    assert rows[0]["post_drift_loss"] > 0
