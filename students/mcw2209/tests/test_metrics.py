import math

import numpy as np
import pandas as pd
import pytest

from env.metrics import Metrics, recovery_times


def run(rewards, **kw):
    m = Metrics(horizon=len(rewards), **kw)
    for r in rewards:
        m.record(r)
    return m


def test_record_signals_log_points():
    m = Metrics(horizon=2500, log_every=1000)
    flags = [m.record(1) for _ in range(2500)]
    assert [i + 1 for i, f in enumerate(flags) if f] == [1000, 2000, 2500]


def test_columns_match_definitions():
    rng = np.random.default_rng(0)
    r = (rng.random(5500) < 0.7).astype(int)
    df = run(r, log_every=1000, rolling_window=300, final_window=2000).to_frame()
    assert list(df.step) == [1000, 2000, 3000, 4000, 5000, 5500]
    for _, row in df.iterrows():
        t = int(row.step)
        cum = r[:t].sum()
        assert row.cumulative_reward == cum
        assert row.regret_oracle93 == pytest.approx(0.93 * t - cum)
        assert row.regret_perfect == t - cum
        assert row.rolling_acc == pytest.approx(r[max(t - 300, 0):t].mean())
        assert row.acc_last100k == pytest.approx(r[max(t - 2000, 0):t].mean())


def test_window_shorter_than_history_at_start():
    df = run([1, 0, 1, 1], log_every=2, rolling_window=10).to_frame()
    assert list(df.rolling_acc) == [0.5, 0.75]


def test_snapshot_extras_expand_arrays():
    m = Metrics(horizon=4, log_every=2)
    for i in range(4):
        if m.record(1):
            m.snapshot({"exp3_p": np.array([0.25, 0.75]) * (i + 1), "lr": 0.1})
    df = m.to_frame()
    assert list(df.columns[-3:]) == ["exp3_p_0", "exp3_p_1", "lr"]
    assert df.exp3_p_1.tolist() == [1.5, 3.0]


def test_summary_and_save(tmp_path):
    r = [1] * 150_000 + [0] * 50_000
    m = run(r, log_every=1000)
    s = m.summary()
    assert s["steps"] == 200_000
    assert s["cumulative_reward"] == 150_000
    assert s["regret_perfect"] == 50_000
    assert s["final_accuracy"] == pytest.approx(0.5)
    p = m.save(tmp_path / "exp" / "0.csv")
    df = pd.read_csv(p)
    assert len(df) == 200 and df.step.iloc[-1] == 200_000


def test_partial_run_frame():
    m = Metrics(horizon=10_000, log_every=1000)
    for _ in range(2500):
        m.record(1)
    assert list(m.to_frame().step) == [1000, 2000, 2500]


def test_recovery_time_basic():
    w = 100
    # 1000 steps at 0.9, drift at 1000 drops to 0, recovers to 0.9 at 1300
    pattern = np.array([1] * 9 + [0])
    r = np.concatenate([np.tile(pattern, 100), np.zeros(300), np.tile(pattern, 70)])
    (rt,) = recovery_times(r, [1000], window=w, tol=0.02)
    # first full post-drift window entirely in the recovered region ends at 1300 + w
    assert rt == pytest.approx(300 + w, abs=10)


def test_recovery_minimum_is_window_and_nan_if_never():
    w = 50
    r = np.ones(400)
    assert recovery_times(r, [200], window=w) == [w]
    r2 = np.concatenate([np.ones(200), np.zeros(200)])
    assert math.isnan(recovery_times(r2, [200], window=w)[0])


def test_recovery_stops_at_next_drift():
    w = 10
    r = np.concatenate([np.ones(100), np.zeros(100), np.ones(100)])
    out = recovery_times(r, [100, 200], window=w)
    assert math.isnan(out[0])  # did not recover before the drift at 200
    assert out[1] == w  # pre-drift level was 0, so first full window counts
