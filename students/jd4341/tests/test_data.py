import numpy as np

from nb.data.covtype import N_ACTIVE, N_CLASSES, N_FEATURES, binarize, fetch_raw


def test_binarized_width_is_94():
    X, _ = fetch_raw()
    B = binarize(X)
    assert B.shape == (581_012, 94)
    assert np.all(B.sum(axis=1) == N_ACTIVE)
    assert np.all(B[:, 50:54].sum(axis=1) == 1)
    assert np.all(B[:, 54:].sum(axis=1) == 1)
    assert np.all(B.sum(axis=0) > 0)


def test_seven_classes(covtype):
    _, labels = covtype
    assert np.array_equal(np.unique(labels), np.arange(N_CLASSES))


def test_cached_contexts_are_sorted_active_indices(covtype):
    active, labels = covtype
    assert active.shape == (len(labels), N_ACTIVE)
    assert active.min() >= 0 and active.max() < N_FEATURES
    assert np.all(np.diff(active, axis=1) > 0)
