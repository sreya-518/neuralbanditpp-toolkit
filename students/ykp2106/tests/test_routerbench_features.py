"""RouterBench prompt embeddings and binary routing context (EXTENSION X8)."""
import numpy as np
import pytest

from src.envs import routerbench_features as rbf


def test_X8_binarized_context_shape_and_one_hot():
    """EXTENSION X8 — 32 dims × 5 equal-frequency bins + category one-hot; binary; 33 active"""
    rng = np.random.default_rng(0); z = rng.random((200, 32)); cat = rng.integers(0, 4, 200)
    X, act = rbf.binarize_context(z, cat, 4)
    assert X.shape == (200, 164) and X.dtype == np.uint8 and set(np.unique(X)) <= {0, 1}
    assert (X.sum(1) == 33).all() and act.shape == (200, 33)
    assert (X[np.arange(200)[:, None], act] == 1).all()
    assert (X[:, :160].reshape(200, 32, 5).sum(0) >= 39).all()  # equal frequency: 40 ± 1 per bin
    assert (X[:, 160:].argmax(1) == cat).all()


def test_X8_category_only_context():
    """EXTENSION X8 (ablation)"""
    X, act = rbf.binarize_context(None, np.array([0, 2, 1]), 3)
    assert X.tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 0]] and act.ravel().tolist() == [0, 2, 1]


def test_X8_reduce_and_scale_range_and_determinism():
    """EXTENSION X8"""
    e = np.random.default_rng(1).normal(size=(300, 384)).astype(np.float32)
    a, b = rbf.reduce_and_scale(e), rbf.reduce_and_scale(e)
    assert a.shape == (300, 32) and np.allclose(a, b) and a.min() == 0.0 and a.max() == 1.0


@pytest.mark.routerbench
def test_X8_real_features():
    """EXTENSION X8 — real data: embed+cat dim = 160 + C with 33 active per row; cat dim = C; cache reused"""
    from src.envs.routerbench_data import load_routerbench

    d = load_routerbench()
    C, n = len(d.category_names), len(d.prompts)
    f = rbf.build_features(d, "embed+cat")
    assert f.dim == 160 + C and f.X.shape == (n, f.dim) and f.active.shape == (n, 33)
    assert (f.X.sum(1) == 33).all() and f.kind == "embed+cat"
    g = rbf.build_features(d, "cat")
    assert g.dim == C and g.X.shape == (n, C) and g.active.shape == (n, 1)
    def boom(*a, **k):
        raise AssertionError("cache miss: recomputed")
    mp = pytest.MonkeyPatch()
    mp.setattr(rbf, "embed_prompts", boom); mp.setattr(rbf, "reduce_and_scale", boom)
    try:
        f2 = rbf.build_features(d, "embed+cat")  # second call must read the cache
    finally:
        mp.undo()
    assert np.array_equal(f.X, f2.X) and np.array_equal(f.active, f2.active)


def test_X8_cache_invalidates_on_category_change(tmp_path, monkeypatch):
    """EXTENSION X8 — same prompts, different category -> feature cache is rebuilt with the new one-hot"""
    from src.envs.routerbench_data import RouterBenchData

    n = 60
    prompts = tuple(f"p{i}" for i in range(n))
    def mk(cat):
        return RouterBenchData(sample_ids=tuple(map(str, range(n))), prompts=prompts,
                               category=np.asarray(cat, dtype=np.int16), category_names=("a", "b", "c"),
                               models=("m",), correct=np.zeros((n, 1), np.uint8), cost=np.ones((n, 1)))
    emb = np.random.default_rng(0).normal(size=(n, 384)).astype(np.float32)
    calls = []
    monkeypatch.setattr(rbf, "embed_prompts", lambda p, batch_size=128, data_dir=None: calls.append(1) or emb)
    c1 = np.arange(n) % 3
    f1 = rbf.build_features(mk(c1), "embed+cat", data_dir=tmp_path)
    f1b = rbf.build_features(mk(c1), "embed+cat", data_dir=tmp_path)
    assert np.array_equal(f1.X, f1b.X) and len(calls) == 1  # cache hit
    c2 = (np.arange(n) + 1) % 3
    f2 = rbf.build_features(mk(c2), "embed+cat", data_dir=tmp_path)
    assert len(calls) == 2 and (f2.X[:, 160:].argmax(1) == c2).all()
    assert not np.array_equal(f1.X[:, 160:], f2.X[:, 160:])
