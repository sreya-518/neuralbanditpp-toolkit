"""RouterBench download / safe load / cleaning (EXTENSION X1-X4)."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.envs import routerbench_data as rbd


def _frame():
    return pd.DataFrame({
        "sample_id": ["mmlu-a.val.0", "mmlu-a.val.1", "gsm8k.test.0", "mtbench.0", "mmlu-a.val.2"],
        "prompt": ["['What is 2+2?']", "plain text", "['Q', 'A']", "[{'role': 'user', 'content': 'Hi'}]", "日本語の質問です"],
        "eval_name": ["mmlu-a", "mmlu-a", "gsm8k", "mtbench", "mmlu-a"],
        "m1": [1.0, 0.0, 0.7, 0.4, 1.0], "m1|total_cost": [1e-4, 1e-4, 2e-4, np.nan, 1e-4],
        "m1|model_response": ["x"] * 5,
        "m2": [0.0, 1.0, 1.0, 0.9, 0.0], "m2|total_cost": [3e-3] * 5, "m2|model_response": ["y"] * 5,
        "oracle_model_to_route_to": ["m1"] * 5})


def test_X2_clean_binarizes_and_drops_nan(monkeypatch):
    """EXTENSION X2 — binarize ≥ 0.5, drop NaN-cost rows, drop non-English, report counts"""
    monkeypatch.setattr(rbd, "MIN_CATEGORY_SIZE", 1)
    data, rep = rbd.clean_routerbench(_frame())
    assert data.models == ("m1", "m2")
    assert rep["n_raw"] == 5 and rep["n_nan_dropped"] == 1 and rep["n_non_english_dropped"] == 1
    assert rep["n_nonbinary_scores"] == 1  # only 0.7 (gsm8k, m1); counted after the NaN-row drop
    assert data.correct.tolist() == [[1, 0], [0, 1], [1, 1]] and data.correct.dtype == np.uint8
    assert data.category_names == ("gsm8k", "mmlu") and rep["n_final"] == 3


def test_X2_prompt_text_parses_list_strings():
    """EXTENSION X2"""
    assert rbd.prompt_text("['Q', 'A']") == "Q\nA"
    assert rbd.prompt_text("[{'role': 'user', 'content': 'Hi'}]") == "Hi"
    assert rbd.prompt_text("not a list [") == "not a list ["


def test_X3_small_categories_dropped():
    """EXTENSION X3 — PLAN 4.1: keep categories with ≥ 50 prompts"""
    _, rep = rbd.clean_routerbench(_frame())  # default MIN_CATEGORY_SIZE = 50 drops everything here
    assert rep["n_final"] == 0 and set(rep["categories_dropped"]) == {"mmlu", "gsm8k"}


def test_X1_restricted_unpickler_blocks_unsafe_globals(tmp_path):
    """EXTENSION X1 — pickle safety"""
    import os
    class Evil:
        def __reduce__(self): return (os.system, ("echo pwned",))
    p = tmp_path / "evil.pkl"; p.write_bytes(pickle.dumps(Evil()))
    assert any(g.endswith("system") for g in rbd.scan_pickle_globals(p))
    with pytest.raises(pickle.UnpicklingError):
        rbd.safe_load_pickle(p)
    ok = tmp_path / "ok.pkl"; _frame().to_pickle(ok)
    assert rbd.check_pickle_globals(ok)
    assert rbd.safe_load_pickle(ok).shape == (5, 10)


def _gadget_pickle(module, name, args):
    """Pickle bytes that REDUCE-call module.name(*args), built by hand so nothing runs."""
    def s(x):
        b = x.encode()
        return b"\x8c" + bytes([len(b)]) + b
    return (b"\x80\x04" + s(module) + s(name) + b"\x93" + s(args[0]) + b"\x85R." if len(args) == 1
            else b"\x80\x04" + s(module) + s(name) + b"\x93" + s(args[0]) + b"}\x86R.")


@pytest.mark.parametrize("module,name,args", [
    ("numpy.testing._private.utils", "runstring", ("x = 1", {})),
    ("pandas", "read_pickle", ("/nonexistent.pkl",)),
    ("numpy", "load", ("/nonexistent.npy",)),
    ("pandas_evil", "x", ("y",)),
])
def test_X1_exact_allowlist_blocks_gadgets(tmp_path, module, name, args):
    """EXTENSION X1 — exact (module, name) allowlist rejects exec / unpickle gadgets"""
    p = tmp_path / "gadget.pkl"; p.write_bytes(_gadget_pickle(module, name, args))
    assert f"{module}.{name}" in rbd.scan_pickle_globals(p)
    with pytest.raises(pickle.UnpicklingError, match=name):
        rbd.safe_load_pickle(p)
    with pytest.raises(pickle.UnpicklingError, match=name):
        rbd.check_pickle_globals(p)


def test_X1_load_refuses_before_unpickling(tmp_path, monkeypatch):
    """EXTENSION X1 — load_routerbench enforces the scan before safe_load_pickle runs"""
    p = tmp_path / "bad.pkl"; p.write_bytes(_gadget_pickle("pandas", "read_pickle", ("/nonexistent.pkl",)))
    monkeypatch.setattr(rbd, "download_routerbench", lambda data_dir: p)
    monkeypatch.setattr(rbd, "safe_load_pickle", lambda path: pytest.fail("loaded despite bad scan"))
    with pytest.raises(pickle.UnpicklingError, match="read_pickle"):
        rbd.load_routerbench(tmp_path / "data")


@pytest.mark.routerbench
def test_X4_real_data_loads():
    """EXTENSION X4 — the real RouterBench 0-shot data loads, cleans and caches"""
    d = rbd.load_routerbench()
    assert len(d.models) == 11
    n = len(d.sample_ids)
    assert n > 30_000 and len(d.prompts) == n and d.correct.shape == (n, 11) and d.cost.shape == (n, 11)
    counts = np.bincount(d.category, minlength=len(d.category_names))
    assert (counts >= rbd.MIN_CATEGORY_SIZE).all()
    assert set(np.unique(d.correct).tolist()) <= {0, 1}
    assert (d.cost > 0).all()
    assert all(p.strip() for p in d.prompts)
    d2 = rbd.load_routerbench()  # second call reads only the cache
    assert d2.models == d.models and d2.category_names == d.category_names
    assert d2.sample_ids == d.sample_ids and d2.prompts == d.prompts
    for a in ("category", "correct", "cost"):
        assert np.array_equal(getattr(d, a), getattr(d2, a))


# ---- Task 7C: arm selection (EXTENSION X11) ----
def _select_data():
    """4 models x 2 categories (10 prompts each); model k is correct on the first c[k][cat] prompts.

    costs are constant per model (1, 10, 100, 1000 milli-USD) so every trio has cost ratios >= 10.
    Trio (m0,m1,m2) passes; (m0,m1,m3) is dominated by m3 in both categories; the two trios
    containing m2 and m3 have non-increasing accuracy.
    """
    from src.envs.routerbench_data import RouterBenchData
    counts = {"m0": (1, 1), "m1": (1, 2), "m2": (1, 5), "m3": (2, 3)}
    models = tuple(counts)
    correct = np.zeros((20, 4), dtype=np.uint8)
    for j, m in enumerate(models):
        for cat in (0, 1):
            correct[cat * 10: cat * 10 + counts[m][cat], j] = 1
    cost = np.tile(np.array([1e-3, 1e-2, 1e-1, 1.0]), (20, 1))
    return RouterBenchData(
        sample_ids=tuple(f"s{i}" for i in range(20)), prompts=tuple(f"p{i}" for i in range(20)),
        category=np.repeat(np.array([0, 1], dtype=np.int16), 10), category_names=("A", "B"),
        models=models, correct=correct, cost=cost)


def test_X11_rank_trios_filters_and_orders():
    """EXTENSION X11 — trios need cost ratios >= 3x, strictly increasing accuracy, no all-category winner"""
    from src.envs import routerbench_select as rs
    d = _select_data()
    ranked = rs.rank_trios(d)
    assert [r["models"] for r in ranked] == [("m0", "m1", "m2")]
    r = ranked[0]
    assert r["accuracy_increasing"] is True
    assert r["best_model_per_category"] == {"A": "m0", "B": "m2"}  # A is a 3-way tie -> cheapest
    assert r["n_categories_best_by"] == {"m0": 1, "m1": 0, "m2": 1}
    # excluded: non-increasing accuracy, and one model winning every category
    nonincr = rs.evaluate_trio(d, ("m1", "m2", "m3"))
    assert nonincr["accuracy_increasing"] is False
    dom = rs.evaluate_trio(d, ("m0", "m1", "m3"))
    assert dom["accuracy_increasing"] is True and dom["n_categories_best_by"]["m3"] == 2
    # the cost-ratio floor applies
    assert rs.rank_trios(d, min_cost_ratio=11.0) == []


def test_X11_oracle_cheapest_correct():
    """EXTENSION X11 — oracle per prompt = cheapest correct arm, else cheapest arm (hand-computed)"""
    from src.envs import routerbench_select as rs
    from src.envs.routerbench_data import RouterBenchData
    correct = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]], dtype=np.uint8)
    cost = np.tile(np.array([0.001, 0.01, 0.1]), (4, 1))
    d = RouterBenchData(sample_ids=tuple("abcd"), prompts=tuple("wxyz"),
                        category=np.zeros(4, dtype=np.int16), category_names=("A",),
                        models=("m0", "m1", "m2"), correct=correct, cost=cost)
    s = rs.evaluate_trio(d, ("m2", "m0", "m1"))  # given out of order; result is sorted by cost
    assert s["models"] == ("m0", "m1", "m2")
    assert s["oracle_accuracy"] == 1.0
    assert s["oracle_mean_cost"] == pytest.approx((0.001 + 0.01 + 0.1 + 0.01) / 4)
    assert s["best_single_accuracy"] == 0.5 and s["headroom"] == 0.5
    assert s["oracle_cost_vs_exp"] == pytest.approx(0.03025 / 0.1)
    assert s["cost_ratios"] == pytest.approx((10.0, 10.0))
    assert s["accuracy"] == pytest.approx((0.25, 0.5, 0.5))
    summ = rs.model_summary(d)
    assert summ["m1"]["accuracy"] == 0.5 and summ["m1"]["per_category_accuracy"] == {"A": 0.5}


@pytest.mark.routerbench
def test_X11_chosen_trio_passes_filters():
    """EXTENSION X11 — the user-chosen trio passes the selection filters and is listed cheap -> expensive"""
    from src.envs import routerbench_select as rs
    d = rbd.load_routerbench()
    assert tuple(rs.CHOSEN_TRIO) in [r["models"] for r in rs.rank_trios(d)]
    cost = rs.model_summary(d)
    costs = [cost[m]["mean_cost"] for m in rs.CHOSEN_TRIO]
    assert costs == sorted(costs) and rs.evaluate_trio(d, rs.CHOSEN_TRIO)["models"] == tuple(rs.CHOSEN_TRIO)


# ---- final-review fixes: cache stamp, local raw file, X4 / X4b unit tests ----
def test_X4_category_of_is_benchmark_family():
    """EXTENSION X4 — category = first token of eval_name before '-' or '.', lower-cased"""
    assert rbd.category_of("mmlu-abstract-algebra") == "mmlu"
    assert rbd.category_of("arc-challenge") == "arc"
    assert rbd.category_of("grade-school-math") == "grade"
    assert rbd.category_of("MTBench.v1") == "mtbench"
    assert rbd.category_of("chinese_zodiac") == "chinese_zodiac"  # underscores stay


def test_X4b_is_english():
    """EXTENSION X4b — ASCII share among non-whitespace >= 0.95; empty / blank text is not English"""
    assert rbd.is_english("What is 2+2?")
    assert rbd.is_english("naïve question about a café with plenty of ordinary ascii text around it ok")  # 2/70 non-ASCII
    assert not rbd.is_english("日本語の質問です")
    assert not rbd.is_english("") and not rbd.is_english("  \n\t")
    assert rbd.is_english("a" * 95 + "é" * 5) and not rbd.is_english("a" * 94 + "é" * 6)  # exactly at the 0.95 edge


def _tmp_raw(tmp_path, monkeypatch):
    """A tiny fake raw pickle at the real raw location, with SHA256 patched to match: no download happens."""
    raw = tmp_path / "data" / "raw" / "routerbench"; raw.mkdir(parents=True)
    pkl = raw / rbd.FILENAME
    rows = 6
    df = pd.DataFrame({
        "sample_id": [f"mmlu-a.val.{i}" for i in range(rows)], "prompt": [f"['Question {i}?']" for i in range(rows)],
        "eval_name": ["mmlu-a"] * rows,
        "m1": [0.4, 0.5, 1.0, 0.0, 0.5, 0.6], "m1|total_cost": [1e-4] * rows,
        "m2": [1.0] * rows, "m2|total_cost": [2e-4] * rows})
    df.to_pickle(pkl)
    monkeypatch.setattr(rbd, "SHA256", rbd._sha256_of(pkl))
    monkeypatch.setattr(rbd, "MIN_CATEGORY_SIZE", 1)

    def no_network(*a, **k):
        raise AssertionError("tried to download")
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_network)
    return tmp_path / "data"


def test_X1_cache_is_stamped_and_rebuilt_on_constant_change(tmp_path, monkeypatch):
    """EXTENSION X1 — the npz cache carries REVISION, SHA256, BINARIZE_AT and MIN_CATEGORY_SIZE; a mismatch (or an
    old unstamped cache) rebuilds from the verified local raw file without downloading"""
    data_dir = _tmp_raw(tmp_path, monkeypatch)
    d1 = rbd.load_routerbench(data_dir)
    assert d1.correct[:, 0].tolist() == [0, 1, 1, 0, 1, 1]  # >= 0.5
    with np.load(data_dir / "processed" / "routerbench.npz") as z:
        stamp = __import__("json").loads(str(z["cache_stamp"]))
    assert stamp == {"revision": rbd.REVISION, "sha256": rbd.SHA256, "binarize_at": 0.5, "min_category_size": 1}
    assert rbd._cache_is_current(data_dir / "processed")
    # unchanged constants: the cache is read, nothing is rebuilt
    with monkeypatch.context() as m:
        m.setattr(rbd, "clean_routerbench", lambda df: pytest.fail("rebuilt a current cache"))
        assert rbd.load_routerbench(data_dir).prompts == d1.prompts
    # changed constant -> stale, rebuilt with the new value
    monkeypatch.setattr(rbd, "BINARIZE_AT", 0.55)
    assert not rbd._cache_is_current(data_dir / "processed")
    d2 = rbd.load_routerbench(data_dir)
    assert d2.correct[:, 0].tolist() == [0, 0, 1, 0, 0, 1]
    assert rbd._cache_is_current(data_dir / "processed")


def test_X1_unstamped_cache_is_rebuilt(tmp_path, monkeypatch):
    """EXTENSION X1 — an npz without a stamp (written before stamping) is treated as stale"""
    data_dir = _tmp_raw(tmp_path, monkeypatch)
    proc = data_dir / "processed"; proc.mkdir()
    np.savez_compressed(proc / "routerbench.npz", category=np.zeros(1, np.int16))
    assert not rbd._cache_is_current(proc)
    d = rbd.load_routerbench(data_dir)
    assert len(d.sample_ids) == 6 and rbd._cache_is_current(proc)


def test_X1_download_reuses_verified_local_file(tmp_path, monkeypatch):
    """EXTENSION X1 — a raw file that exists and passes the SHA-256 is returned without any download"""
    data_dir = _tmp_raw(tmp_path, monkeypatch)
    assert rbd.download_routerbench(data_dir) == data_dir / "raw" / "routerbench" / rbd.FILENAME


def test_atomic_write_uses_unique_temp_names(tmp_path, monkeypatch):
    """Cache writers use a unique temp file in the same directory (no fixed '.tmp'), left no stray file"""
    from src.envs import routerbench_features as rbf
    for mod in (rbd, rbf):
        seen = []
        real = mod.os.replace
        monkeypatch.setattr(mod.os, "replace", lambda a, b: (seen.append(Path(a).name), real(a, b))[1])
        out = tmp_path / f"{mod.__name__}.bin"
        mod._atomic_write(out, lambda f: f.write(b"x")); mod._atomic_write(out, lambda f: f.write(b"y"))
        monkeypatch.undo()
        assert out.read_bytes() == b"y" and len(set(seen)) == 2 and all(n != out.name + ".tmp" for n in seen)
        assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(out.name)) == [out.name]
