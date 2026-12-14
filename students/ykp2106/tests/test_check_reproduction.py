import numpy as np

from experiments.check_reproduction import evaluate

P, T, SEEDS = 500, 1500, 3
STAT = {"random": 0.14, "banditron": 0.5, "linucb": 0.7, "cts": 0.69, "nb2": 0.8, "nb3": 0.72}


def _bern(rng: np.random.Generator, rate: float) -> np.ndarray:
    return (rng.random((SEEDS, T)) < rate).astype(np.uint8)


def _step(rng: np.random.Generator, first: float, later: float) -> np.ndarray:
    """Rate `first` for the first period, `later` afterwards (a drift at t = P)."""
    rates = np.r_[np.full(P, first), np.full(T - P, later)]
    return (rng.random((SEEDS, T)) < rates).astype(np.uint8)


def _curves(nb2=(0.8, 0.8), nb3=(0.85, 0.85)) -> dict:
    rng = np.random.default_rng(0)
    c = {("covertype", a): _bern(rng, r) for a, r in STAT.items()}
    c[("covertype_drift", "random")] = _bern(rng, 0.14)
    c[("covertype_drift", "banditron")] = _bern(rng, 0.5)
    for a in ("linucb", "cts"):  # strong until the first drift, then collapse below Banditron
        c[("covertype_drift", a)] = _step(rng, 0.75, 0.3)
    c[("covertype_drift", "nb2")] = _step(rng, *nb2)
    c[("covertype_drift", "nb3")] = _step(rng, *nb3)
    return c


def test_all_claims_hold_on_synthetic_data():
    out = evaluate(_curves(), P)
    assert out["claims"] == {k: True for k in "abcdef"}, out["details"]


def test_claim_e_flips_when_nb2_beats_nb3():
    assert evaluate(_curves(nb2=(0.9, 0.9), nb3=(0.8, 0.8)), P)["claims"]["e"] is False


def test_claim_f_fails_when_nb2_never_recovers():
    out = evaluate(_curves(nb2=(0.8, 0.55)), P)
    assert out["claims"]["f"] is False


def test_missing_runs_give_none_not_crash():
    c = _curves()
    del c[("covertype_drift", "nb3")]
    out = evaluate(c, P)
    assert out["claims"]["e"] is None and out["claims"]["a"] is True


def _nb_only(T_: int, rates2: list[float], rates3: list[float]) -> dict:
    """Drift-env NB2/NB3 curves with piecewise-constant rate per period of P steps (last one open-ended)."""
    rng = np.random.default_rng(1)

    def mk(rates):
        r = np.repeat(rates, P)[:T_]
        r = np.r_[r, np.full(T_ - len(r), rates[-1])]
        return (rng.random((SEEDS, T_)) < r).astype(np.uint8)
    return {("covertype_drift", "nb2"): mk(rates2), ("covertype_drift", "nb3"): mk(rates3)}


def test_claim_f_ignores_censored_last_drift():
    # T=1200: drift at 1000 has only 200 observable steps (< 0.7P + P/10) so no recovery there is censored.
    c = _nb_only(1200, [0.8, 0.8, 0.3], [0.8, 0.8, 0.8])
    out = evaluate(c, P)
    assert out["claims"]["f"] is True
    assert out["details"]["stabilization"]["nb2"][1000] == {"censored": 150}


def test_claim_f_fails_on_uncensored_drift_without_recovery():
    c = _nb_only(1500, [0.8, 0.3, 0.3], [0.8, 0.8, 0.8])  # drift at 500 never recovers, observable
    out = evaluate(c, P)
    assert out["claims"]["f"] is False and out["details"]["stabilization"]["nb2"][500] is None


def test_load_curves_lists_stale_run_as_missing(tmp_path):
    import yaml
    from pathlib import Path
    from experiments.check_reproduction import load_curves
    from src.results_io import save_run
    from src.simulate import RunResult
    cfg = yaml.safe_load(Path("experiments/configs/reproduction.yaml").read_text())
    cfg.update(envs=["covertype"], algos={"random": {}}, smoke={**cfg["smoke"], "seeds": [0, 1]})
    for seed, T_ in ((0, 20_000), (1, 100)):  # seed 1 is stale (wrong T, wrong length)
        meta = {"T": T_, "drift_period": 5_000, "hparams": {}}
        save_run(tmp_path, "covertype", "random", seed, RunResult(np.zeros(T_, np.uint8), np.zeros(T_, np.int8), 0.0), meta)
    curves, found, missing, prov = load_curves(tmp_path, cfg, smoke=True)
    assert curves[("covertype", "random")].shape == (1, 20_000)
    assert found == {"covertype/random": 1} and missing == ["covertype/random/seed_1 (stale: T=100)"]
    assert len(prov) == 1 and prov[0]["commit"] == "unknown"  # synthetic meta has no git fields


def _prov_runs():
    base = {"dirty": False, "numpy": "2.4.6", "numba": "0.68.1"}
    return [{**base, "commit": "aaaaaaa"}] * 3 + [{**base, "commit": "bbbbbbb", "dirty": True}]


def test_provenance_warns_on_mixed_commits_dirty_and_head_mismatch():
    from experiments.check_reproduction import render_report, summarize_provenance
    prov = summarize_provenance(_prov_runs(), {"commit": "a" * 40, "dirty": False})
    assert prov["commits"] == {"aaaaaaa": 3, "bbbbbbb": 1} and prov["dirty_runs"] == 1 and prov["n_runs"] == 4
    assert len(prov["warnings"]) == 3
    out = evaluate(_curves(), P)
    rep = render_report(out, {}, [], 3, False, P, prov)
    assert "## Provenance" in rep and "| aaaaaaa | 3 |" in rep
    assert "WARNING: runs come from 2 different commits" in rep
    assert "WARNING: 1 run(s) were produced from a dirty working tree" in rep
    assert "differ from the current HEAD aaaaaaa" in rep


def test_provenance_clean_single_commit_has_no_warning():
    from experiments.check_reproduction import render_report, summarize_provenance
    runs = [{"commit": "aaaaaaa", "dirty": False, "numpy": "2.4.6", "numba": "0.68.1"}] * 2
    prov = summarize_provenance(runs, {"commit": "a" * 40, "dirty": True})
    assert prov["warnings"] == []
    assert "WARNING" not in render_report(evaluate(_curves(), P), {}, [], 3, False, P, prov)


def test_report_has_regret_range_legend():
    from experiments.check_reproduction import render_report
    rep = render_report(evaluate(_curves(), P), {}, [], 3, False, P)
    assert "For range targets, Difference (%) is measured from the range midpoint" in rep


def test_summary_shows_percent_accuracy_regret_and_no_pass_column():
    from experiments.check_reproduction import render_report
    rep = render_report(evaluate(_curves(), P), {}, [], 3, False, P)
    summary = rep.split("## Summary, stationary covertype")[1].split("## Regret at T")[0]
    rows = [line for line in summary.splitlines() if line.startswith("| ") and not line.startswith("| Algorithm")]
    assert {row.split("|")[1].strip() for row in rows} == {"random", "banditron", "linucb", "cts", "nb2", "nb3"}
    assert all(row.rstrip().endswith("|") and "M |" in row for row in rows)  # every algo has a regret
    assert "PASS" not in rep.split("## Qualitative claims")[0] and "FAIL" not in rep.split("## Qualitative claims")[0]
