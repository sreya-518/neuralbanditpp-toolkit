"""Paper tables: number formatting, content from synthetic JSON, completeness warnings, snapshot copies."""
from experiments import make_tables as mt
from experiments.check_reproduction import ACCURACY_TARGETS, REGRET_RANGE, REGRET_TARGETS


def _ci(m, c=0.1):
    return {"mean": m, "ci": c}


def test_fmt_pm():
    assert mt.fmt_pm(77.163, 0.171, 1) == "77.2 {\\scriptsize$\\pm$0.2}"
    assert mt.fmt_pm(0.5042, 0.0049, 3) == "0.504 {\\scriptsize$\\pm$0.005}"
    assert mt.fmt_pm(1.53, 0.32, 1, signed=True) == "$+$1.5 {\\scriptsize$\\pm$0.3}"
    assert mt.fmt_pm(0.0, 0.0, 1, signed=True) == "0.0 {\\scriptsize$\\pm$0.0}"
    assert mt.fmt_pm(-1.53, 0.32, 1) == "$-$1.5 {\\scriptsize$\\pm$0.3}"
    assert mt.fmt_pm(-0.01, 0.0, 1) == "0.0 {\\scriptsize$\\pm$0.0}"  # no "-0.0"
    assert mt.tex_escape("50% of A_B & C") == "50\\% of A\\_B \\& C"


def _rep(seeds=10):
    algos = ("random", "banditron", "linucb", "cts", "nb2", "nb3")
    acc, reg = {}, {}
    for i, a in enumerate(algos):
        t = ACCURACY_TARGETS.get(a)
        m = 0.5 + 0.05 * i
        acc[a] = {"n": seeds, "mean": m, "ci": 0.002, "target": t, "diff": None if t is None else m - t, "pass": None}
        reg[f"covertype/{a}"] = {"n": seeds, "mean": 1.0e6 - 1e5 * i, "ci": 5000.0}
    return {"smoke": False, "missing": [], "seeds_found": {f"covertype/{a}": seeds for a in algos},
            "accuracy": acc, "regret": reg}


def test_reproduction_table():
    tex = mt.table_reproduction(_rep())
    assert "\\label{tab:reproduction}" in tex and "\\caption{" in tex and "\\begin{table*}" in tex
    assert "pass" not in tex.lower() and "\\checkmark" not in tex
    row = next(line for line in tex.splitlines() if line.startswith("NB2"))
    # NB2: ours 0.5 + 0.05*4 = 70.0, paper 76, delta -6.0
    assert "70.0" in row and "76" in row and "$-$6.0" in row
    rnd = next(line for line in tex.splitlines() if line.startswith("Random"))
    assert "--" in rnd
    # paper regret: NB2 stationary uses the range from check_reproduction
    lo, hi = REGRET_RANGE
    assert f"{lo / 1e6:.2f}" in row and f"{hi / 1e6:.2f}" in row
    ban = next(line for line in tex.splitlines() if line.startswith("Banditron"))
    assert f"{REGRET_TARGETS[('covertype', 'banditron')] / 1e6:.2f}" in ban


def _row(acc, cost, bud, gain, seeds=20):
    return {"seeds": seeds, "accuracy_pct": _ci(acc), "mean_cost": _ci(cost, 0.005), "budget_pct": _ci(bud),
            "gain_pts": None if gain is None else _ci(gain)}


def _summ(seeds=20):
    refs = {"random": (60.7, 0.36), "nb2": (84.4, 0.98), "nb3": (83.7, 0.92), "always_cheap": (30.2, 0.014),
            "always_mid": (67.2, 0.074), "always_exp": (85.0, 1.0), "oracle": (91.7, 0.19)}
    tables = {}
    for q in (0.25, 0.5, 0.75):
        rows = {k: _row(a, c, 100 * c / q, None, seeds) for k, (a, c) in refs.items()}
        for i, k in enumerate(("ca_nb2", "ca_nb3", "ca_linucb", "ca_lints")):
            rows[k] = _row(70 + 14 * q + i, 0.1 + 0.8 * q, 99.0 + i, 1.0 + i + q, seeds)
        tables[f"b{q:.2f}"] = {"q": q, "B": q, "rows": rows}
    return {"smoke": False, "missing": [], "tables": {"iid": tables}}


def test_routing_table():
    tex = mt.table_routing_main(_summ())
    assert "\\label{tab:routing_main}" in tex and "\\begin{table*}" in tex and "\\tabcolsep}{3pt}" in tex
    row = next(line for line in tex.splitlines() if line.startswith("CA-LinUCB"))
    # q=0.25: acc 70+3.5+2 = 75.5, budget 101.0, gain 1+2+0.25 = 3.25 -> 3.2 or 3.3; q=0.75 acc 82.5
    assert "75.5" in row and "101.0" in row and "82.5" in row
    assert row.count("scriptsize") == 9
    gpt4 = next(line for line in tex.splitlines() if line.startswith("Always GPT-4"))
    assert "85.0" in gpt4 and "1.000" in gpt4
    assert any(line.startswith("Oracle") for line in tex.splitlines())


def _abl(seeds=20):
    def r(name, acc, d, b):
        return {"variant": name, "seeds": seeds, "accuracy_pct": _ci(acc), "delta_acc": _ci(d),
                "budget_pct": _ci(b), "delta_spend": _ci(0.0)}
    rows = [r("default (`ca_nb2`)", 77.2, 0.0, 99.5), r("controller off (`ca_nb2_fixed_0.25`)", 73.8, -3.4, 51.3),
            r("eta_small", 76.0, -1.2, 99.0), r("eta_large", 77.0, -0.2, 98.0), r("single_nb1", 75.9, -1.3, 97.0),
            r("committee_nb3 (`ca_nb3`)", 77.3, 0.1, 100.5), r("cat_only", 77.1, -0.1, 99.1),
            r("gamma_0.05", 76.8, -0.4, 99.9), r("exp3_correctness", 74.0, -3.2, 96.0)]

    def oo(name, facc, fcost):
        return {"fixed": name, "q": 0.25, "B": 0.26, "seeds": seeds, "fixed_acc": _ci(facc), "fixed_cost": _ci(fcost, 0.006),
                "on_acc": _ci(72.3), "on_cost": _ci(0.262, 0.005), "delta_acc": _ci(72.3 - facc, 0.3), "spend_gap_pct": 1.0}
    shift = {}
    for q in (0.25, 0.5, 0.75):
        rows_s = {}
        for k, pre in (("ca_nb2", 78.0), ("ca_nb3", 77.0), ("ca_linucb", 79.0), ("oracle", 90.2)):
            rows_s[k] = {"seeds": seeds, "acc_pre": _ci(pre), "acc_post": _ci(pre - 1.0), "change": _ci(-1.0, 0.7),
                         "budget_half1": _ci(100 * q), "budget_half2": _ci(90 + 10 * q)}
        shift[f"b{q:.2f}"] = {"q": q, "B": q, "rows": rows_s}
    return {"smoke": False, "missing": [], "ablation_rows": rows,
            "controller_on_off": [oo("ca_nb2_fixed_0.25", 73.8, 0.260), oo("controller_off_fair", 73.2, 0.249)],
            "shift_windows": shift, "shift_tables": {"tables": {}}}


def test_ablations_and_shift_tables():
    tex = mt.table_ablations(_abl())
    assert "\\label{tab:ablations}" in tex and "\\begin{table*}" in tex  # long row labels: full width
    assert any(line.startswith("Per-arm committees (NB3)") for line in tex.splitlines())
    row = next(line for line in tex.splitlines() if line.startswith("Single NB model"))
    assert "$-$1.3" in row and "97.0" in row
    assert "0.260" in tex and "0.249" in tex and "0.262" in tex  # both costs, on and off
    assert "73.2" in tex and "73.8" in tex
    tex = mt.table_shift(_abl())
    assert "\\label{tab:shift}" in tex and "\\begin{table}[tp]" in tex  # one column
    row = next(line for line in tex.splitlines() if line.startswith("CA-NB2"))
    assert "78.0" in row and "77.0" in row and "$-$1.0" in row
    assert any(line.startswith("Oracle") for line in tex.splitlines())
    # ca_nb2 spend per half: half1 = 100 q, half2 = 90 + 10 q
    assert "50.0" in tex and "97.5" in tex


def test_incomplete_results_warn():
    summ = _summ(seeds=5)
    summ["missing"] = ["x"]
    tables, warns = mt.build_tables(_rep(), summ, _abl(seeds=20), n_rep=10, n_main=20, n_abl=20)
    assert warns and all(w.startswith("[routing]") for w in warns)
    assert tables["routing_main"].startswith("% WARNING:")
    assert not tables["ablations"].startswith("% WARNING")
    rep = _rep(seeds=3)
    _, warns = mt.build_tables(rep, _summ(), _abl(), n_rep=10, n_main=20, n_abl=20)
    assert any(w.startswith("[reproduction]") for w in warns)
    tables, warns = mt.build_tables(_rep(), _summ(), _abl(), n_rep=10, n_main=20, n_abl=20)
    assert not warns and not any(t.startswith("%") for t in tables.values())


def test_deterministic():
    a = mt.build_tables(_rep(), _summ(), _abl(), 10, 20, 20)
    b = mt.build_tables(_rep(), _summ(), _abl(), 10, 20, 20)
    assert a == b


def test_snapshot_copies(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.md").write_text("A")
    (src / "b.md").write_text("B")
    dest = tmp_path / "out" / "results"
    paths = mt.copy_snapshots({"x.md": src / "a.md", "y.md": src / "b.md"}, dest)
    assert [p.name for p in paths] == ["x.md", "y.md"]
    assert (dest / "x.md").read_text() == "A" and (dest / "y.md").read_text() == "B"


def test_incomplete_ablations_warn_in_both_tables():
    abl = _abl(seeds=20)
    abl["shift_windows"]["b0.50"]["rows"]["ca_nb2"]["seeds"] = 3
    tables, warns = mt.build_tables(_rep(), _summ(), abl, 10, 20, 20)
    assert any(w.startswith("[ablations]") and "3/20" in w for w in warns)
    for name in ("ablations", "shift"):
        assert tables[name].startswith("% WARNING: [ablations]"), name
    assert not tables["routing_main"].startswith("%")
    abl2 = _abl(seeds=20)
    abl2["controller_on_off"][1]["seeds"] = 2
    tables, _ = mt.build_tables(_rep(), _summ(), abl2, 10, 20, 20)
    assert tables["ablations"].startswith("% WARNING:") and tables["shift"].startswith("% WARNING:")


def test_signed_columns():
    tex = mt.table_shift(_abl())
    assert "$+$" not in tex.split("Oracle")[0]  # negative changes only before Oracle
    oracle = next(line for line in tex.splitlines() if line.startswith("Oracle"))
    assert oracle.count("$+$") == 0  # synthetic oracle change is -1.0 like the others
    assert "$+$" in mt.table_routing_main(_summ())


def test_smoke_writes_nothing_under_paper(tmp_path, monkeypatch):
    import json

    import yaml
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "keep.txt").write_text("x")
    cfgs = {}
    for name, d in (("rep", "results/smoke"), ("main", "results/smoke_routing"), ("abl", "results/smoke_routing_ablations")):
        (tmp_path / d).mkdir(parents=True)
        cfgs[name] = tmp_path / f"{name}.yaml"
        cfgs[name].write_text(yaml.safe_dump({"seeds": [0, 1, 2], "results_dir": "results/full_" + name,
                                              "smoke": {"seeds": [0, 1], "results_dir": d}}))
    (tmp_path / "results/smoke/reproduction_report.json").write_text(json.dumps(_rep(seeds=2)))
    (tmp_path / "results/smoke/reproduction_report.md").write_text("r")
    (tmp_path / "results/smoke_routing/summary.json").write_text(json.dumps(_summ(seeds=2)))
    (tmp_path / "results/smoke_routing/summary.md").write_text("m")
    (tmp_path / "results/smoke_routing_ablations/summary.json").write_text(json.dumps(_abl(seeds=2)))
    (tmp_path / "results/smoke_routing_ablations/summary.md").write_text("a")
    monkeypatch.chdir(tmp_path)
    mt.main(["--smoke", "--repro-config", str(cfgs["rep"]), "--config", str(cfgs["main"]),
             "--ablation-config", str(cfgs["abl"])])
    assert sorted(p.name for p in (tmp_path / "paper").rglob("*")) == ["keep.txt"]
    out = tmp_path / "results/smoke_tables"
    assert sorted(p.name for p in (out / "tables").iterdir()) == ["ablations.tex", "reproduction.tex", "routing_main.tex", "shift.tex"]
    assert (out / "results/routing_summary.md").read_text() == "m"
