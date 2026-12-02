"""Aggregate all runs into the paper's tables (paper/tables/*.tex), figures
(figures/*.pdf|png) and a machine-readable summary (results/summary.json).

    python scripts/analyze.py
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from nbpp.envs.routing import C_MAX, load_routing  # noqa: E402
from nbpp.evaluation.naming import routing_glob  # noqa: E402

FIG = os.path.join(ROOT, "figures")
TAB = os.path.join(ROOT, "paper", "tables")
COV = os.path.join(ROOT, "results", "covertype")
RT = os.path.join(ROOT, "results", "routing")

# Reference categorical palette, fixed slot per algorithm (validated with the
# dataviz validator: adjacent CVD dE >= 9.1).  Our method always takes slot 1.
COLOR = {"NB++": "#2a78d6", "NB3": "#eb6834", "NB2": "#1baf7a", "NB1": "#eda100",
         "LinUCB": "#e87ba4", "LinTS": "#008300", "NeuralTS": "#6250d6",
         "Banditron": "#e34948", "kNN router": "#52514e", "kNN router (price-aware)": "#52514e",
         "Always GPT-4": "#898781", "Random": "#898781", "NB3 w/o IPW": "#eb6834"}
LABEL = {"NB++": "NeuralBandit++ (ours)", "NB1": "NeuralBandit1", "NB2": "NeuralBandit2",
         "NB3": "NeuralBandit3", "LinTS": "LinTS (CTS)", "kNN router": "kNN router (supervised)",
         "kNN router (price-aware)": "kNN router, price-aware", "Always GPT-4": "Always GPT-4"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.8,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
    "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
})


def style(a):
    base = a.split(" w/o")[0]
    ls = "-" if base.startswith("NB") else ("--" if a in ("LinUCB", "LinTS", "NeuralTS", "Banditron") else ":")
    return dict(color=COLOR.get(a, MUTED), ls=ls, lw=1.8 if a == "NB++" else 1.1,
                label=LABEL.get(a, a), zorder=5 if a == "NB++" else 3)


def save(fig, name):
    """Save to figures/ (PDF + PNG) and a copy of the PDF next to the paper."""
    paper_fig = os.path.join(ROOT, "paper", "figures")
    for d in (FIG, paper_fig):
        os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(paper_fig, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def legend_handles(axes):
    """Unique (handle, label) pairs across all panels, in drawing order."""
    seen, hs, ls = set(), [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l)
                hs.append(h)
                ls.append(l)
    return hs, ls


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), (1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def fmt(x, nd=3, pm=None):
    return f"{x:.{nd}f}" if pm is None else f"{x:.{nd}f}$\\pm${pm:.{nd}f}"


def fmtci(t, nd=3):
    return fmt(t[0], nd, t[1])


def slug(name):
    return name.replace("+", "p").replace("/", "").replace(" ", "_")


# ============================================================== Forest Cover
COV_ALGOS = ["NB1", "NB2", "NB3", "NB++", "LinUCB", "LinTS", "Banditron", "NeuralTS"]
PAPER_ACC = {"NB2": 0.76, "NB3": 0.73, "LinUCB": 0.72, "LinTS": 0.73, "Banditron": 0.57}


def load_cov(setting, algo):
    files = sorted(glob.glob(os.path.join(COV, f"{setting}__{slug(algo)}__seed*.npz")))
    if not files:
        return None
    runs = [np.load(f) for f in files]
    return {"hits": np.stack([r["hits"] for r in runs]), "runtime": np.array([float(r["runtime"]) for r in runs]),
            "T": int(runs[0]["T"]), "bin": int(runs[0]["bin_size"]),
            "seeds": [int(f.split("seed")[-1][:-4]) for f in files]}


def recovery(acc, drift_bins, horizon=500, window=10, frac=0.95):
    """Rounds (in bins) until the trailing-window accuracy regains ``frac`` of
    the accuracy of the 50 bins before each drift (censored at ``horizon``)."""
    out = []
    for t in drift_bins:
        pre = acc[t - 50:t].mean()
        ma = np.convolve(acc[t:t + horizon], np.ones(window) / window, mode="valid")
        hit = np.flatnonzero(ma >= frac * pre)
        out.append((hit[0] + window) if len(hit) else horizon)
    return np.array(out)


def covertype_results():
    summary, rows = {}, []
    for algo in COV_ALGOS + ["NB3 w/o IPW"]:
        st, dr = load_cov("stationary", algo), load_cov("drift", algo)
        if st is None and dr is None:
            continue
        s = {}
        if st is not None:
            acc_last = st["hits"][:, -100:].sum(1) / 100_000
            s["stat_acc"] = ci(acc_last)
            s["stat_regret"] = ci((st["bin"] - st["hits"]).sum(1))
            s["stat_seeds"] = len(st["seeds"])
            s["us_per_step"] = float(np.mean(st["runtime"] / st["T"] * 1e6))
        if dr is not None:
            acc = dr["hits"] / dr["bin"]
            dbins = [500, 1000, 1500]
            rec = np.array([recovery(a, dbins).mean() for a in acc]) * dr["bin"]
            post = np.array([np.mean([dr["bin"] * 100 - h[t:t + 100].sum() for t in dbins]) for h in dr["hits"]])
            s["drift_acc"] = ci(acc[:, -100:].mean(1))
            s["drift_regret"] = ci((dr["bin"] - dr["hits"]).sum(1))
            s["drift_recovery"] = ci(rec)
            s["drift_post_regret"] = ci(post)
            s["drift_seeds"] = len(dr["seeds"])
        summary[algo] = s
    return summary


def covertype_table(summary):
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Stationary} & \multicolumn{3}{c}{Class rotation every 500k rounds} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
             r"Algorithm & Paper & Ours & Accuracy & Regret ($\times10^5$) & Recovery (k rounds) \\", r"\midrule"]
    order = ["Banditron", "LinUCB", "LinTS", "NeuralTS", "NB1", "NB2", "NB3", "NB3 w/o IPW", "NB++"]
    for a in order:
        if a not in summary:
            continue
        s = summary[a]
        paper = f"{PAPER_ACC[a]:.2f}" if a in PAPER_ACC else "--"
        name = LABEL.get(a, a).replace("(ours)", "").strip()
        if a == "NB3 w/o IPW":
            name = r"\quad NB3 without IPW"
        if a == "NB++":
            name = r"\textbf{NeuralBandit++}"
            lines.append(r"\midrule")
        st = fmtci(s["stat_acc"]) if "stat_acc" in s else "--"
        if "drift_acc" in s:
            da, rg, rc = fmtci(s["drift_acc"]), fmt(s["drift_regret"][0] / 1e5, 2, s["drift_regret"][1] / 1e5), \
                fmt(s["drift_recovery"][0] / 1e3, 0, s["drift_recovery"][1] / 1e3)
        else:
            da = rg = rc = "--"
        lines.append(f"{name} & {paper} & {st} & {da} & {rg} & {rc} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def covertype_figure():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), sharey=False)
    for ax, setting, title in zip(axes, ["stationary", "drift"],
                                  ["Stationary stream", "Classes rotated every 500k rounds"]):
        for a in COV_ALGOS:
            r = load_cov(setting, a)
            if r is None:
                continue
            reg = np.cumsum(r["bin"] - r["hits"], axis=1).mean(0)
            x = np.arange(1, len(reg) + 1) * r["bin"] / 1e6
            ax.plot(x, reg / 1e5, **style(a))
        if setting == "drift":
            for t in (0.5, 1.0, 1.5):
                ax.axvline(t, color=AXIS, lw=0.8, ls=(0, (2, 2)), zorder=1)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("Rounds (millions)")
        ax.set_ylabel(r"Cumulative regret ($\times10^5$)")
    h, l = legend_handles(axes)
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    save(fig, "covertype_regret")


def ablation_cov(summary):
    """Forest Cover ablations on the seeds that every variant has finished."""
    out = {}
    names = ["NB++", "NB++ w/o TS", "NB++ w/o replay", "NB++ w/o discount", "NB++ w/o bootstrap",
             "NB3 w/o IPW"]
    runs = {a: load_cov("drift", a) for a in names}
    runs = {a: r for a, r in runs.items() if r is not None}
    if not runs:
        return out
    common = sorted(set.intersection(*(set(r["seeds"]) for r in runs.values())))
    for a, r in runs.items():
        idx = [r["seeds"].index(s) for s in common]
        hits = r["hits"][idx]
        acc = hits / r["bin"]
        rec = np.array([recovery(x, [500, 1000, 1500]).mean() for x in acc]) * r["bin"]
        out[a] = {"regret": ci((r["bin"] - hits).sum(1)), "acc": ci(acc[:, -100:].mean(1)),
                  "recovery": ci(rec), "n": len(idx)}
    return out


# ============================================================== Routing
def load_rt(exp, scen, lam, algo, rep="emb"):
    pat = os.path.join(RT, exp, routing_glob(scen, lam, algo, rep))
    files = sorted(glob.glob(pat), key=lambda f: int(f.split("_s")[-1][:-4]))
    if not files:
        return None
    runs = [np.load(f, allow_pickle=True) for f in files]
    d = {k: np.stack([r[k] for r in runs]) for k in ("util", "best", "quality", "cost", "counts")}
    d.update(T=int(runs[0]["T"]), bin=int(runs[0]["bin"]), change_t=int(runs[0]["change_t"]),
             models=list(runs[0]["models"]), runtime=np.array([float(r["runtime"]) for r in runs]),
             n=len(runs))
    return d


def rt_metrics(d, start_bin=0, end_bin=None):
    sl = slice(start_bin, end_bin)
    n_rounds = d["counts"][:, sl].sum(axis=(1, 2))
    u = d["util"][:, sl].sum(1) / n_rounds
    q = d["quality"][:, sl].sum(1) / n_rounds
    c = d["cost"][:, sl].sum(1) / n_rounds * 1000
    reg = (d["best"][:, sl] - d["util"][:, sl]).sum(1)
    return {"util": u, "quality": q, "cost": c, "regret": reg}


MAIN = ["Random", "Always GPT-4", "kNN router", "LinUCB", "LinTS", "NeuralTS", "NB1", "NB2", "NB3", "NB++"]


def routing_main():
    res = {}
    for a in MAIN:
        d = load_rt("main", "stationary", 0.1, a)
        if d is None:
            continue
        m = rt_metrics(d)
        last = rt_metrics(d, start_bin=d["util"].shape[1] - 50)
        res[a] = {k: ci(v) for k, v in m.items()}
        res[a]["util_last5k"] = ci(last["util"])
        res[a]["ms_per_step"] = float(np.mean(d["runtime"]) / d["T"] * 1e3)
        res[a]["_raw_util"] = m["util"].tolist()
    return res


def routing_main_table(res, data):
    U = data.Q[data.online] - 0.1 * np.minimum(data.Ct[data.online], C_MAX)
    oracle = U.max(1).mean()
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Router & Utility $\uparrow$ & Last 5k $\uparrow$ & Quality $\uparrow$ & Cost (\$/1k) $\downarrow$ & ms/round \\",
             r"\midrule"]
    for a in MAIN:
        if a not in res:
            continue
        r = res[a]
        name = LABEL.get(a, a).replace(" (ours)", "")
        if a == "NB++":
            name = r"\textbf{NeuralBandit++}"
        if a == "LinUCB" or a == "NB1":
            lines.append(r"\midrule")
        lines.append(f"{name} & {fmtci(r['util'])} & {fmt(r['util_last5k'][0])} & {fmt(r['quality'][0])} & "
                     f"{fmt(r['cost'][0], 2)} & {r['ms_per_step']:.2f} \\\\")
    lines += [r"\midrule", f"Oracle (hindsight) & {oracle:.3f} & -- & -- & -- & -- \\\\",
              r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines), float(oracle)


def smooth(x, w=10):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def routing_curve_figure():
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    for a in ["NB1", "NB2", "NB3", "LinUCB", "NeuralTS", "NB++"]:
        d = load_rt("main", "stationary", 0.1, a)
        if d is None:
            continue
        u = (d["util"].sum(0) / d["counts"].sum(axis=(0, 2)))
        y = smooth(u, 20)
        x = (np.arange(len(y)) + 20) * d["bin"] / 1e3
        ax.plot(x, y, **style(a))
    for a in ["kNN router", "Always GPT-4"]:
        d = load_rt("main", "stationary", 0.1, a)
        if d is not None:
            m = d["util"].sum() / d["counts"].sum()
            ax.axhline(m, **{**style(a), "lw": 1.0})
    ax.set_xlabel("Prompts routed (thousands)")
    ax.set_ylabel("Utility, 2k-prompt moving avg.")
    ax.set_title(r"RouterBench, $\lambda=0.1$", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3, fontsize=5.8)
    fig.tight_layout()
    save(fig, "routing_learning")


DRIFT_ALGOS = ["NB2", "NB3", "NB++", "LinUCB", "LinTS", "NeuralTS", "kNN router", "kNN router (price-aware)"]


def routing_drift():
    res = {}
    for scen in ("new_model", "price_cut", "task_shift"):
        res[scen] = {}
        for a in DRIFT_ALGOS:
            d = load_rt("drift", scen, 0.1, a)
            if d is None:
                continue
            cb = d["change_t"] // d["bin"]
            whole, after = rt_metrics(d), rt_metrics(d, start_bin=cb)
            first = rt_metrics(d, start_bin=cb, end_bin=cb + 50)
            r = {"util": ci(whole["util"]), "util_after": ci(after["util"]),
                 "regret_first5k": ci(first["regret"]), "n": d["n"]}
            cnt = d["counts"]
            if scen == "new_model":
                share = cnt[:, cb:, -1].sum(1) / cnt[:, cb:].sum(axis=(1, 2))
                r["new_share"] = ci(share)
            if scen == "price_cut":
                g = d["models"].index("GPT-4")
                r["gpt4_before"] = ci(cnt[:, :cb, g].sum(1) / cnt[:, :cb].sum(axis=(1, 2)))
                r["gpt4_after"] = ci(cnt[:, cb:, g].sum(1) / cnt[:, cb:].sum(axis=(1, 2)))
            res[scen][a] = r
    return res


def routing_drift_table(res):
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{New model (GPT-4 joins)} & \multicolumn{2}{c}{Price cut (GPT-4 $\times0.1$)} & \multicolumn{2}{c}{Task shift} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Router & After & Regret 5k & After & Regret 5k & After & Regret 5k \\", r"\midrule"]
    for a in DRIFT_ALGOS:
        cells = []
        for scen in ("new_model", "price_cut", "task_shift"):
            r = res.get(scen, {}).get(a)
            if r is None:
                cells += ["--", "--"]
            else:
                cells += [fmt(r["util_after"][0]), f"{r['regret_first5k'][0]:.0f}"]
        if all(c == "--" for c in cells):
            continue
        name = LABEL.get(a, a).replace(" (ours)", "")
        if a == "NB++":
            name = r"\textbf{NeuralBandit++}"
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def routing_drift_figure():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
    titles = {"new_model": "GPT-4 joins after 1/3 of the stream",
              "price_cut": "GPT-4 price cut 10x half-way",
              "task_shift": "Multiple-choice, then generation tasks"}
    for ax, scen in zip(axes, ("new_model", "price_cut", "task_shift")):
        for a in ["NB2", "NB3", "LinUCB", "NeuralTS", "kNN router", "NB++"]:
            d = load_rt("drift", scen, 0.1, a)
            if d is None:
                continue
            gap = (d["best"] - d["util"]).sum(0) / d["counts"].sum(axis=(0, 2))
            y = smooth(gap, 10)
            x = (np.arange(len(y)) + 10) * d["bin"] / 1e3
            ax.plot(x, y, **style(a))
            ax.axvline(d["change_t"] / 1e3, color=AXIS, lw=0.8, ls=(0, (2, 2)), zorder=1)
        ax.set_title(titles[scen], loc="left", fontsize=7)
        ax.set_xlabel("Prompts routed (thousands)")
    axes[0].set_ylabel("Regret per prompt (1k avg.)")
    h, l = legend_handles(axes)
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    save(fig, "routing_drift")


def pareto_figure(data):
    lams = [0.0, 0.03, 0.1, 0.3, 1.0]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    on = data.online
    q_models = data.Q[on].mean(0)
    c_models = data.cost_usd[on].mean(0) * 1000
    ax.scatter(c_models, q_models, s=14, color=AXIS, zorder=2, edgecolor="white", linewidth=0.5)
    for i, m in enumerate(data.models):
        if m in ("GPT-4", "Yi-34B", "Mixtral-8x7B", "Mistral-7B", "Claude-2", "Llama-2-70B"):
            ax.annotate(m, (c_models[i], q_models[i]), fontsize=5.3, color=MUTED,
                        xytext=(3, -2), textcoords="offset points")
    pts = {}
    for a in ["NB3", "LinUCB", "NeuralTS", "kNN router", "NB++"]:
        xs, ys = [], []
        for lam in lams:
            d = load_rt("main" if lam == 0.1 else "pareto", "stationary", lam, a)
            if d is None:
                continue
            m = rt_metrics(d)
            xs.append(m["cost"].mean())
            ys.append(m["quality"].mean())
        if xs:
            o = np.argsort(xs)
            st = style(a)
            ax.plot(np.array(xs)[o], np.array(ys)[o], marker="o", ms=3.2, mec="white", mew=0.5, **st)
            pts[a] = list(zip(xs, ys))
    ax.set_xscale("log")
    ax.set_xlabel("Cost per 1k prompts (USD, log scale)")
    ax.set_ylabel("Mean quality")
    ax.set_title(r"Cost-quality trade-off as $\lambda$ varies", loc="left")
    ax.legend(loc="lower right", fontsize=5.8)
    fig.tight_layout()
    save(fig, "routing_pareto")
    return pts


ABL = ["NB++", "NB++ w/o TS", "NB++ w/o replay", "NB++ w/o discount", "NB++ w/o bootstrap", "NB++ w/o optimism"]
DIAG = ["NB++ lean", "NB3 w/o IPW"]
SCENS = ("stationary", "new_model", "price_cut", "task_shift")


def _first5(d):
    """Restrict a main/drift run set to seeds 2-6, the seeds of the ablations."""
    if d is None:
        return None
    return {k: (v[:5] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == d["n"] else v)
            for k, v in d.items()}


def routing_ablation():
    res, raw = {}, {}
    for scen in SCENS:
        for a in ABL + DIAG:
            if a == "NB++":
                d = _first5(load_rt("main" if scen == "stationary" else "drift", scen, 0.1, a))
            else:
                d = load_rt("ablation", scen, 0.1, a)
            if d is None:
                continue
            u = rt_metrics(d)["util"]
            raw[(a, scen)] = u
            res.setdefault(a, {})[scen] = ci(u)
    for (a, scen), u in raw.items():          # paired difference: full NB++ minus variant
        full = raw.get(("NB++", scen))
        if a != "NB++" and full is not None and len(full) == len(u):
            res[a][scen + "_diff"] = paired(full, u)
    for a in ["NB++", "LinUCB"]:
        d = load_rt("ablation", "stationary", 0.1, a, rep="lsa")
        if d is not None:
            res.setdefault(a + " [TF-IDF]", {})["stationary"] = ci(rt_metrics(d)["util"])
    d = _first5(load_rt("main", "stationary", 0.1, "LinUCB"))
    if d is not None:
        res["LinUCB [MiniLM]"] = {"stationary": ci(rt_metrics(d)["util"])}
    return res


def ablation_table(cov_abl, rt_abl):
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & Forest Cover (drift) & \multicolumn{4}{c}{RouterBench utility, $\lambda=0.1$} \\",
             r"\cmidrule(lr){2-2}\cmidrule(lr){3-6}",
             r"Variant & Regret ($\times10^5$) & Stationary & New model & Price cut & Task shift \\", r"\midrule"]
    names = {"NB++": r"NeuralBandit++ (full)", "NB++ w/o TS": r"\quad -- committee exploration ($\tau{=}0$)",
             "NB++ w/o replay": r"\quad -- sliding-window replay", "NB++ w/o discount": r"\quad -- EXP3 discount",
             "NB++ w/o bootstrap": r"\quad -- Poisson bootstrap", "NB++ w/o optimism": r"\quad -- optimistic new arms"}
    for a in ABL:
        c = cov_abl.get(a)
        cell = fmt(c["regret"][0] / 1e5, 2, c["regret"][1] / 1e5) if c else "--"
        r = rt_abl.get(a, {})
        cells = [fmtci(r[s]) if s in r else "--" for s in ("stationary", "new_model", "price_cut", "task_shift")]
        lines.append(f"{names[a]} & {cell} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    diag = {"NB++ lean": r"Replay only (no TS, bootstrap, discount)", "NB3 w/o IPW": r"\NB{3} without IPW"}
    for a in DIAG:
        c = cov_abl.get(a)
        cell = fmt(c["regret"][0] / 1e5, 2, c["regret"][1] / 1e5) if c else "--"
        r = rt_abl.get(a, {})
        cells = [fmtci(r[s]) if s in r else "--" for s in SCENS]
        lines.append(f"{diag[a]} & {cell} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    enc = {"NB++ [TF-IDF]": r"\nbpp, TF-IDF/LSA contexts", "LinUCB [TF-IDF]": r"LinUCB, TF-IDF/LSA contexts",
           "LinUCB [MiniLM]": r"LinUCB, MiniLM contexts (same seeds)"}
    for a in ["NB++ [TF-IDF]", "LinUCB [TF-IDF]", "LinUCB [MiniLM]"]:
        if a in rt_abl:
            lines.append(f"{enc[a]} & -- & {fmtci(rt_abl[a]['stationary'])} & -- & -- & -- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def paired(res_a, res_b):
    a, b = np.array(res_a), np.array(res_b)
    n = min(len(a), len(b))
    t = stats.ttest_rel(a[:n], b[:n])
    return float(np.mean(a[:n] - b[:n])), float(t.pvalue)


def main():
    os.makedirs(TAB, exist_ok=True)
    summary = {}
    cov = covertype_results()
    summary["covertype"] = cov
    if cov:
        open(os.path.join(TAB, "covertype.tex"), "w").write(covertype_table(cov))
        covertype_figure()
    cov_abl = ablation_cov(cov)
    summary["covertype_ablation"] = cov_abl

    data = load_routing(os.path.join(ROOT, "data"))
    rmain = routing_main()
    if rmain:
        tab, oracle = routing_main_table(rmain, data)
        open(os.path.join(TAB, "routing_main.tex"), "w").write(tab)
        summary["routing_oracle"] = oracle
        routing_curve_figure()
        tests = {}
        for b in ["NB1", "NB2", "NB3", "LinUCB", "LinTS", "NeuralTS", "Always GPT-4", "kNN router"]:
            if "NB++" in rmain and b in rmain:
                tests[b] = paired(rmain["NB++"]["_raw_util"], rmain[b]["_raw_util"])
        summary["routing_main_tests"] = tests
    summary["routing_main"] = {a: {k: v for k, v in r.items() if not k.startswith("_")} for a, r in rmain.items()}
    rdrift = routing_drift()
    summary["routing_drift"] = rdrift
    if any(rdrift.values()):
        open(os.path.join(TAB, "routing_drift.tex"), "w").write(routing_drift_table(rdrift))
        routing_drift_figure()
    # outputs below are only rewritten when their runs exist, so a partial
    # reproduction (e.g. `python reproduce.py`) keeps the shipped versions
    if glob.glob(os.path.join(RT, "pareto", "*.npz")):
        summary["pareto"] = pareto_figure(data)
    rabl = routing_ablation()
    summary["routing_ablation"] = rabl
    if cov_abl or glob.glob(os.path.join(RT, "ablation", "*.npz")):
        open(os.path.join(TAB, "ablation.tex"), "w").write(ablation_table(cov_abl, rabl))
    with open(os.path.join(ROOT, "results", "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: v for k, v in summary.items() if k != "pareto"}, indent=1,
                     default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))[:6000])


if __name__ == "__main__":
    main()
