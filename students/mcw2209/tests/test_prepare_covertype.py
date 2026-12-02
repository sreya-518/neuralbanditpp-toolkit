"""Tests for data/prepare_covertype.py.

Unit tests run on synthetic data. Tests marked with `processed` check the real
data/processed/covertype_94.npz and are skipped if it hasn't been built yet.
"""

import gzip
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import prepare_covertype as pc  # noqa: E402


def synthetic_raw(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    cont = rng.integers(0, 4000, size=(n, pc.N_CONTINUOUS))
    wild = np.eye(pc.N_WILDERNESS, dtype=np.int64)[rng.integers(0, pc.N_WILDERNESS, n)]
    soil = np.eye(pc.N_SOIL, dtype=np.int64)[rng.integers(0, pc.N_SOIL, n)]
    y = rng.integers(1, pc.N_CLASSES + 1, size=(n, 1))
    return np.hstack([cont, wild, soil, y])


# ---------------------------------------------------------------- unit tests


def test_feature_shape_is_94():
    X, y, edges = pc.encode(synthetic_raw())
    assert X.shape[1] == 94
    assert len(pc.feature_names()) == 94
    assert edges.shape == (10, 4)


def test_encoding_is_binary_with_one_hot_blocks():
    X, _, _ = pc.encode(synthetic_raw())
    assert X.dtype == np.uint8
    assert set(np.unique(X)) <= {0, 1}
    # each continuous column -> exactly one active bin
    blocks = X[:, :50].reshape(len(X), 10, 5)
    assert np.all(blocks.sum(axis=2) == 1)
    # one wilderness, one soil
    assert np.all(X[:, 50:54].sum(1) == 1)
    assert np.all(X[:, 54:94].sum(1) == 1)
    assert np.all(X.sum(1) == 12)


def test_categorical_columns_pass_through():
    raw = synthetic_raw()
    X, _, _ = pc.encode(raw)
    np.testing.assert_array_equal(X[:, 50:], raw[:, 10:54])


def test_labels_mapped_to_zero_based_arms():
    raw = synthetic_raw()
    _, y, _ = pc.encode(raw)
    np.testing.assert_array_equal(y, raw[:, -1] - 1)
    assert y.min() >= 0 and y.max() <= 6


def test_equal_frequency_bins_on_distinct_values():
    n = 1000
    cont = np.tile(np.arange(n)[:, None], (1, 10))
    edges = pc.compute_bin_edges(cont)
    oh = pc.one_hot_bins(cont, edges).reshape(n, 10, 5)
    np.testing.assert_array_equal(oh.sum(axis=0), np.full((10, 5), n // 5))


def test_bin_boundaries_are_monotone_and_left_closed():
    edges = np.array([[10.0, 20.0, 30.0, 40.0]])
    vals = np.array([[-5], [9], [10], [19], [20], [40], [1000]])
    bins = pc.one_hot_bins(vals, edges).argmax(1)
    np.testing.assert_array_equal(bins, [0, 0, 1, 1, 2, 4, 4])


def test_explicit_edges_are_reused():
    raw = synthetic_raw()
    _, _, edges = pc.encode(raw)
    X_sub, _, edges_sub = pc.encode(raw[:50], edges=edges)
    X_full, _, _ = pc.encode(raw, edges=edges)
    assert edges_sub is edges
    np.testing.assert_array_equal(X_sub, X_full[:50])


def test_encode_rejects_bad_input():
    raw = synthetic_raw()
    bad = raw.copy()
    bad[0, 10] = 2
    with pytest.raises(ValueError):
        pc.encode(bad)
    bad = raw.copy()
    bad[0, -1] = 8
    with pytest.raises(ValueError):
        pc.encode(bad)


def test_shuffle_is_deterministic_permutation():
    X, y, _ = pc.encode(synthetic_raw())
    X1, y1, p1 = pc.shuffle(X, y, seed=0)
    X2, y2, p2 = pc.shuffle(X, y, seed=0)
    _, _, p3 = pc.shuffle(X, y, seed=1)
    np.testing.assert_array_equal(p1, p2)
    assert not np.array_equal(p1, p3)
    np.testing.assert_array_equal(np.sort(p1), np.arange(len(y)))
    np.testing.assert_array_equal(X1, X[p1])
    np.testing.assert_array_equal(y1, y[p1])


def test_load_raw_roundtrip_gz(tmp_path):
    raw = synthetic_raw(50)
    path = tmp_path / "covtype.data.gz"
    with gzip.open(path, "wt") as f:
        np.savetxt(f, raw, delimiter=",", fmt="%d")
    np.testing.assert_array_equal(pc.load_raw(path), raw)


# ------------------------------------------------- processed-dataset checks

processed = pytest.mark.skipif(
    not pc.DEFAULT_OUT.exists(),
    reason="run `python data/prepare_covertype.py` first",
)


@pytest.fixture(scope="module")
def npz():
    with np.load(pc.DEFAULT_OUT) as d:
        return {k: d[k] for k in d.files}


@processed
def test_processed_shape_and_dtype(npz):
    X, y = npz["X"], npz["y"]
    assert X.shape == (581_012, 94)
    assert X.dtype == np.uint8
    assert y.shape == (581_012,)
    assert y.min() == 0 and y.max() == 6


@processed
def test_processed_rows_are_valid_one_hot(npz):
    X = npz["X"]
    assert np.all(X[:, :50].reshape(-1, 10, 5).sum(2) == 1)
    assert np.all(X[:, 50:54].sum(1) == 1)
    assert np.all(X[:, 54:].sum(1) == 1)


@processed
def test_processed_class_counts_match_uci(npz):
    expected = [211840, 283301, 35754, 2747, 9493, 17367, 20510]
    np.testing.assert_array_equal(np.bincount(npz["y"], minlength=7), expected)


@processed
def test_processed_bins_are_roughly_equal_frequency(npz):
    frac = npz["X"][:, :50].reshape(-1, 10, 5).mean(0)
    # integer-valued columns have ties at the edges, so not exactly 0.2
    assert np.all(np.abs(frac - 0.2) < 0.04), frac


@processed
def test_processed_is_shuffled_with_recorded_seed(npz):
    perm = npz["perm"]
    expected = np.random.default_rng(int(npz["shuffle_seed"])).permutation(len(perm))
    np.testing.assert_array_equal(perm, expected)
    assert str(npz["raw_sha256"]) == pc.RAW_SHA256
