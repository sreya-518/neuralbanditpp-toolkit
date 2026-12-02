import numpy as np
import pytest

from env.stream import DEFAULT_DATA, Stream, load_covertype, random_offset


def toy(n=10, k=7):
    X = np.arange(n * 3, dtype=np.uint8).reshape(n, 3)
    y = np.arange(n) % k
    return X, y


def test_starts_at_offset_and_wraps_around():
    X, y = toy(n=10)
    s = Stream(X, y, horizon=25, offset=7)
    np.testing.assert_array_equal(s.indices[:6], [7, 8, 9, 0, 1, 2])
    np.testing.assert_array_equal(s.indices, (7 + np.arange(25)) % 10)
    for t in range(25):
        np.testing.assert_array_equal(s.context(t), X[(7 + t) % 10])
        assert s.label(t) == y[(7 + t) % 10]


def test_offset_is_reduced_mod_n():
    X, y = toy(n=10)
    assert Stream(X, y, horizon=5, offset=23).offset == 3


def test_no_drift_labels_unchanged():
    X, y = toy(n=10)
    s = Stream(X, y, horizon=40, offset=3)
    np.testing.assert_array_equal(s.labels, y[s.indices])
    assert s.drift_steps() == []


def test_drift_rotates_labels_cyclically():
    n, k, every = 14, 7, 5
    X, y = toy(n=n, k=k)
    s = Stream(X, y, horizon=37, offset=4, drift_every=every)
    for t in range(37):
        base = y[(4 + t) % n]
        assert s.label(t) == (base + t // every) % k
    # first drift: 0->1, ..., 6->0 (paper's 1->2, ..., 7->1)
    t = every
    assert s.label(t) == (y[(4 + t) % n] + 1) % k
    assert s.drift_steps() == [5, 10, 15, 20, 25, 30, 35]


def test_k_drifts_return_to_original_labels():
    X, y = toy(n=10)
    s = Stream(X, y, horizon=80, drift_every=10)
    # after 7 rotations (steps 70..79) labels are back to the originals
    np.testing.assert_array_equal(s.labels[70:80], y[s.indices[70:80]])
    np.testing.assert_array_equal(s.labels[60:70], (y[s.indices[60:70]] + 6) % 7)


def test_reward_is_one_only_for_true_label():
    X, y = toy()
    s = Stream(X, y, horizon=20, offset=2, drift_every=6)
    for t in range(20):
        r = [s.reward(t, a) for a in range(7)]
        assert sum(r) == 1 and r[s.label(t)] == 1


def test_iter_matches_indexing_and_dtype():
    X, y = toy()
    s = Stream(X, y, horizon=23, offset=5, drift_every=4)
    items = list(s)
    assert len(items) == len(s) == 23
    for t, x, lab in items:
        assert x.dtype == np.float32
        np.testing.assert_array_equal(x, s.context(t))
        assert lab == s.label(t)


def test_random_offset_is_seeded():
    a = random_offset(581_012, np.random.default_rng(3))
    b = random_offset(581_012, np.random.default_rng(3))
    c = random_offset(581_012, np.random.default_rng(4))
    assert a == b and a != c and 0 <= a < 581_012


def test_rejects_bad_arguments():
    X, y = toy()
    with pytest.raises(ValueError):
        Stream(X, y[:-1], horizon=5)
    with pytest.raises(ValueError):
        Stream(X, y, horizon=0)
    with pytest.raises(ValueError):
        Stream(X, y, horizon=5, drift_every=0)


@pytest.mark.skipif(not DEFAULT_DATA.exists(), reason="processed data not built")
def test_real_data_stream_wraps():
    X, y = load_covertype()
    n = len(y)
    s = Stream(X, y, horizon=1_000, offset=n - 500, drift_every=500)
    assert s.context(0).shape == (94,)
    assert s.indices[499] == n - 1 and s.indices[500] == 0
    assert s.label(500) == (y[0] + 1) % 7
