import numpy as np
import pytest

from nb.env import BanditEnv


def test_same_seed_gives_same_stream(covtype):
    a = BanditEnv(*covtype, seed=3, T=10_000)
    b = BanditEnv(*covtype, seed=3, T=10_000)
    c = BanditEnv(*covtype, seed=4, T=10_000)
    assert np.array_equal(a.rows, b.rows) and np.array_equal(a.labels, b.labels)
    assert not np.array_equal(a.rows, c.rows)


def test_stream_loops_over_the_shuffled_dataset(covtype):
    n = len(covtype[1])
    env = BanditEnv(*covtype, seed=0, T=n + 10)
    assert len(np.unique(env.rows[:n])) == n
    assert np.array_equal(env.rows[n:], env.rows[:10])


def test_drift_every_500k_shifts_labels_by_one(covtype):
    T = 500_010
    base = BanditEnv(*covtype, seed=1, T=T)
    drift = BanditEnv(*covtype, seed=1, T=T, drift_every=500_000)
    assert np.array_equal(drift.rows, base.rows)
    assert np.array_equal(drift.labels[:500_000], base.labels[:500_000])
    assert np.array_equal(drift.labels[500_000:], (base.labels[500_000:] + 1) % 7)
    assert drift.drifts == [500_000]


def test_accelerated_drift_every_5k_changes_every_label(covtype):
    T = 20_000
    base = BanditEnv(*covtype, seed=100, T=T)
    drift = BanditEnv(*covtype, seed=100, T=T, drift_every=5_000)
    assert np.array_equal(drift.labels, (base.labels + np.arange(T) // 5_000) % 7)
    assert np.all(drift.labels[5_000:] != base.labels[5_000:])
    assert drift.drifts == [5_000, 10_000, 15_000]


def test_drift_kinds_keep_the_stream(covtype):
    base = BanditEnv(*covtype, seed=2, T=30_000)
    for kind, transition in (("gradual", 5_000), ("permutation", None)):
        env = BanditEnv(*covtype, seed=2, T=30_000, drift_every=10_000, kind=kind, transition=transition)
        assert np.array_equal(env.rows, base.rows) and env.drifts == [10_000, 20_000]
        assert np.array_equal(env.labels[:10_000], base.labels[:10_000])
    with pytest.raises(ValueError):
        BanditEnv(*covtype, seed=2, T=100, drift_every=50, kind="sudden")


def test_gradual_drift_phases_each_shift_in(covtype):
    T, D, W = 30_000, 10_000, 5_000
    base = BanditEnv(*covtype, seed=2, T=T).labels
    labels = BanditEnv(*covtype, seed=2, T=T, drift_every=D, kind="gradual", transition=W).labels
    segment = np.arange(T) // D
    new = labels == (base + segment) % 7
    assert np.all(new | (labels == (base + segment - 1) % 7))
    assert np.all(new[D + W:2 * D]) and np.all(new[2 * D + W:])
    first, second = new[D:D + W // 2].mean(), new[D + W // 2:D + W].mean()
    assert 0.15 < first < 0.35 and 0.65 < second < 0.85


def test_permutation_drift_remaps_each_segment(covtype):
    T, D = 30_000, 10_000
    base = BanditEnv(*covtype, seed=2, T=T).labels
    labels = BanditEnv(*covtype, seed=2, T=T, drift_every=D, kind="permutation").labels
    for j in range(3):
        seg = slice(j * D, (j + 1) * D)
        pairs = set(zip(base[seg].tolist(), labels[seg].tolist()))
        assert len(pairs) == len({c for c, _ in pairs}) == len({m for _, m in pairs})
        if j == 0:
            assert all(c == m for c, m in pairs)


def test_only_the_true_class_is_rewarded(covtype):
    env = BanditEnv(*covtype, seed=0, T=100, drift_every=50)
    for t in range(100):
        rewards = [env.reward(t, k) for k in range(env.n_arms)]
        assert sum(rewards) == 1.0 and rewards[env.labels[t]] == 1.0
