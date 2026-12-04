import numpy as np
import pytest

from nbandit import StreamConfig, load_covtype, make_stream
from nbandit.data import N_ROWS


@pytest.fixture(scope="module")
def data():
    return load_covtype()


def test_dataset_shape(data):
    assert data.X.shape == (N_ROWS, 94)
    assert data.X.dtype == np.uint8
    assert set(np.unique(data.X)) <= {0, 1}
    assert data.k == 7 and data.y.min() == 0
    assert len(data.feature_names) == 94


def test_active_indices_match_dense(data):
    assert data.active.shape == (N_ROWS, 12)
    rows = np.arange(0, N_ROWS, 997)
    for r in rows:
        assert set(np.nonzero(data.X[r])[0]) == set(data.active[r].tolist())


def test_equal_frequency_bins(data):
    # each of the first 50 columns is a quantile bin -> roughly 20% of rows each (Slope is the most uneven)
    shares = data.X[:, :50].mean(axis=0)
    assert np.all((shares > 0.15) & (shares < 0.26))
    # exactly one bin active per continuous variable
    assert np.all(data.X[:, :50].reshape(N_ROWS, 10, 5).sum(axis=2) == 1)


def test_stationary_stream(data):
    s = make_stream(data, StreamConfig(T=1_000_000, seed=3))
    assert s.T == 1_000_000
    assert np.array_equal(s.labels, s.true_labels)
    assert len(s.drift_points) == 0
    # played in a loop: rows repeat with period N
    assert np.array_equal(s.rows[:1000], s.rows[N_ROWS : N_ROWS + 1000])


def test_reproducible_and_seed_dependent(data):
    a = make_stream(data, StreamConfig(T=1000, seed=1))
    b = make_stream(data, StreamConfig(T=1000, seed=1))
    c = make_stream(data, StreamConfig(T=1000, seed=2))
    assert np.array_equal(a.rows, b.rows)
    assert not np.array_equal(a.rows, c.rows)


def test_cycle_drift(data):
    s = make_stream(data, StreamConfig(T=1_600_000, seed=0, drift_every=500_000))
    assert s.drift_points.tolist() == [500_000, 1_000_000, 1_500_000]
    for d, (lo, hi) in enumerate([(0, 500_000), (500_000, 1_000_000), (1_000_000, 1_500_000)]):
        assert np.array_equal(s.labels[lo:hi], (s.true_labels[lo:hi] + d) % 7)
    # class 1 -> 2, ..., 7 -> 1 in the paper's 1-based notation
    assert s.label_maps[1].tolist() == [1, 2, 3, 4, 5, 6, 0]


def test_permutation_drift(data):
    s = make_stream(data, StreamConfig(T=200_000, seed=0, drift_every=100_000, drift_type="permutation"))
    m = s.label_maps[1]
    assert sorted(m.tolist()) == list(range(7))
    assert np.array_equal(s.labels[100_000:], m[s.true_labels[100_000:]])



def test_partial_drift(data):
    s = make_stream(data, StreamConfig(T=300_000, seed=0, drift_every=100_000, drift_type="partial", partial_k=3))
    for d in range(1, 3):
        prev, cur = s.label_maps[d - 1], s.label_maps[d]
        assert sorted(cur.tolist()) == list(range(7))
        assert int((prev != cur).sum()) == 3  # exactly 3 actions change meaning
    lo = 100_000
    assert np.array_equal(s.labels[lo:lo + 1000], s.label_maps[1][s.true_labels[lo:lo + 1000]])


def test_recurring_drift(data):
    s = make_stream(data, StreamConfig(T=500_000, seed=0, drift_every=100_000, drift_type="recurring"))
    m = s.label_maps
    assert np.array_equal(m[0], m[2]) and np.array_equal(m[1], m[3]) and not np.array_equal(m[0], m[1])


def test_gradual_drift(data):
    T, every, trans = 400_000, 200_000, 100_000
    s = make_stream(data, StreamConfig(T=T, seed=0, drift_every=every, transition=trans))
    new = (s.true_labels + 1) % 7
    follows_new = s.labels == new
    assert np.all(~follows_new[:every] | (s.true_labels[:every] == new[:every]))  # never before the drift
    first, last = follows_new[every:every + 10_000].mean(), follows_new[every + 90_000:every + 100_000].mean()
    assert first < 0.1 and last > 0.9  # probability of the new rules rises from 0 to 1
    assert follows_new[every + trans:].all()  # fully new after the transition
    # abrupt streams are unchanged by the new option
    a = make_stream(data, StreamConfig(T=T, seed=0, drift_every=every))
    assert np.array_equal(a.labels[:every], s.labels[:every])
