"""Routing figures (Figs. 2-4): shared styling, completeness warnings and rendering from synthetic results."""
import json

import numpy as np

from experiments import plot_fig1
from experiments.plot_routing import ABLATION_ROWS, ROUTERS, check_complete, plot_ablations, plot_pareto, plot_shift
from experiments.plot_style import METHOD_STYLE

MAIN = ("random", "nb2", "nb3", "always_cheap", "always_mid", "always_exp", "ca_nb2_fixed_0.25",
        "ca_nb2_fixed_0.5", "ca_nb2_fixed_1.0", "ca_nb2", "ca_nb3", "ca_linucb", "ca_lints", "oracle")


def _ci(m, c=0.1):
    return {"mean": m, "ci": c}


def _row(acc, cost, seeds=20):
    return {"seeds": seeds, "accuracy_pct": _ci(acc), "mean_cost": _ci(cost, 0.005), "budget_pct": _ci(100.0)}


def _summary(seeds=20, smoke=False, missing=()):
    base = {"random": (60.7, 0.36), "nb2": (84.4, 0.98), "nb3": (83.7, 0.92), "always_cheap": (30.2, 0.014),
            "always_mid": (67.2, 0.074), "always_exp": (85.0, 1.0), "ca_nb2_fixed_0.25": (73.8, 0.26),
            "ca_nb2_fixed_0.5": (67.1, 0.084), "ca_nb2_fixed_1.0": (66.5, 0.075), "oracle": (91.7, 0.19)}
    tables = {}
    for q in (0.25, 0.5, 0.75):
        rows = dict(base)
        for k, off in (("ca_nb2", 0), ("ca_nb3", -1), ("ca_linucb", 1), ("ca_lints", 0.5)):
            rows[k] = (70 + 14 * q + off, 0.1 + 0.8 * q)
        tables[f"b{q:.2f}"] = {"q": q, "B": 0.26, "rows": {k: _row(a, c, seeds) for k, (a, c) in rows.items()}}
    return {"smoke": smoke, "missing": list(missing), "arms": ["a", "b", "c"], "tables": {"iid": tables}}


def test_style_one_color_per_entity():
    for k in MAIN + ("mix", "banditron", "linucb", "cts"):
        st = METHOD_STYLE[k]
        assert {"color", "ls", "marker", "label"} <= set(st)
    for k, st in plot_fig1.STYLE.items():
        assert st["color"] == METHOD_STYLE[k]["color"]
    assert METHOD_STYLE["ca_nb2"]["color"] == METHOD_STYLE["nb2"]["color"] == "#2a78d6"
    assert METHOD_STYLE["oracle"]["color"] == "#0b0b0b"
    assert METHOD_STYLE["mix"]["color"] == METHOD_STYLE["always_mid"]["color"] == "#4a4945"
    # distinct entities (other than the documented plain/context-aware pairs) never share a color
    pairs = {frozenset(p) for p in (("nb2", "ca_nb2"), ("nb3", "ca_nb3"), ("linucb", "ca_linucb"), ("cts", "ca_lints"),
                                    ("always_cheap", "always_mid"), ("always_cheap", "always_exp"),
                                    ("always_mid", "always_exp"), ("always_mid", "mix"), ("always_exp", "mix"),
                                    ("always_cheap", "mix"))}
    keys = [k for k in METHOD_STYLE if not k.startswith("ca_nb2_fixed")]
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if METHOD_STYLE[a]["color"] == METHOD_STYLE[b]["color"]:
                assert frozenset((a, b)) in pairs, (a, b)


def test_every_entity_plotted_by_plot_routing_has_a_style():
    used = set(ROUTERS) | {ent for _, _, ent in ABLATION_ROWS} | {"always_cheap", "always_mid", "always_exp", "random",
                                                                   "oracle", "nb2", "nb3", "mix", "ca_nb2_fixed_0.25",
                                                                   "ca_nb2_fixed_0.5", "ca_nb2_fixed_1.0"}
    assert used <= set(METHOD_STYLE)


def test_check_complete_flags_missing_smoke_and_short_seeds():
    assert check_complete(_summary(), 20) == []
    assert any("missing" in w for w in check_complete(_summary(missing=["iid/ca_nb2/b0.50/seed_3"]), 20))
    assert any("smoke" in w for w in check_complete(_summary(smoke=True), 20))
    s = _summary()
    s["tables"]["iid"]["b0.50"]["rows"]["ca_nb2"]["seeds"] = 19
    w = check_complete(s, 20)
    assert len(w) == 1 and "19" in w[0] and "ca_nb2" in w[0]
    a = _ablations()
    assert check_complete(a, 20) == []
    a["ablation_rows"][3]["seeds"] = 18
    w = check_complete(a, 20)
    assert len(w) == 1 and "eta_small" in w[0] and "18" in w[0]


def _write_shift_runs(root, seeds=(0, 1, 2), T=1500):
    rng = np.random.default_rng(0)
    for method in ("ca_nb2", "ca_linucb"):
        for q, lab in ((0.25, "b0.25"), (0.5, "b0.50"), (0.75, "b0.75")):
            d = root / "shift" / method / lab
            d.mkdir(parents=True)
            for s in seeds:
                np.savez(d / f"seed_{s}.npz", correct=(rng.random(T) < 0.7).astype(np.uint8),
                         cost_norm=rng.random(T) * 0.5, oracle_correct=(rng.random(T) < 0.9).astype(np.uint8),
                         oracle_cost_norm=rng.random(T) * 0.2)
                (d / f"seed_{s}.json").write_text(json.dumps({"B": 0.25, "n_steps": T, "budget_q": q}))


def _ablations():
    names = ["default (`ca_nb2`)", "controller off (`ca_nb2_fixed_0.25`)", "controller off, fair (`controller_off_fair`)",
             "eta_small", "eta_large", "single_nb1", "committee_nb3 (`ca_nb3`)", "cat_only", "gamma_0.05",
             "exp3_correctness"]
    rows = [{"variant": n, "seeds": 20, "accuracy_pct": _ci(77.0), "delta_acc": _ci(-0.1 * i, 0.25),
             "budget_pct": _ci(99.0), "delta_spend": _ci(0.0)} for i, n in enumerate(names)]
    return {"ablation_rows": rows}


def test_pareto_shift_ablation_render(tmp_path):
    out = [plot_pareto(_summary(), tmp_path / "fig2")]
    _write_shift_runs(tmp_path / "runs")
    out.append(plot_shift(tmp_path / "runs", {"seeds": [0, 1, 2], "budgets": [0.25, 0.5, 0.75]}, tmp_path / "fig3"))
    out.append(plot_ablations(_ablations(), tmp_path / "fig4"))
    for paths in out:
        assert [p.suffix for p in paths] == [".png", ".pdf"]
        assert all(p.exists() and p.stat().st_size > 5_000 for p in paths)
