"""Paper figures and tables (plan paper/plans/phase-6f.md): python scripts/make_paper.py [fig1 ... fig5 table1 table2 table3 appendix | all]

Reads saved runs (results/raw/) and result CSVs only; writes paper/figures/*.{pdf,png} and paper/tables/*.{csv,tex,md}.
Seeds 0-9 everywhere except Fig 5 and Table 3 (the 6g follow-up, fresh seeds 10-19). Tests: seed-paired 2 x SE (plan D1).
"""

import functools
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluation.metrics import clicks_lost, paired_clear, trailing_mean, two_se  # noqa: E402
from llm_report import FOREST_DRIFTS, PAIRS, SHIFTS, VERSIONS_6G, VERSIONS_6G_FOREST, WINDOW, per_seed  # noqa: E402

FIG, TAB = ROOT / "paper/figures", ROOT / "paper/tables"
ONE, FULL = 3.33, 7.0  # ACM sigconf column / text width, inches
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
STYLE = {  # one colour per version in every figure (Okabe-Ito; plan D7, R8): (colour, line style, marker)
    "Random": ("#AAAAAA", "--", "."), "LinUCB": ("#555555", "-.", "."), "NB1": ("#0072B2", "-", "o"),
    "NB2": ("#E69F00", "-", "o"), "NB3": ("#CC79A7", "-", "o"), "Slow fade": ("#009E73", "-", "o"),
    "Boost every alarm": ("#56B4E9", "-", "o"), "Wait-and-recheck rule": ("#D55E00", "-", "o"),
    "Full model (LLM)": ("#000000", "-", "o"), "LLM looks later": ("#000000", "--", "s"),
    "LLM with category check": ("#000000", ":", "^")}
SEEDS, CHANGES = range(10), 3  # seeds 0-9; changes 1-3 decide (Forest drift 4 has a 250k window: reported only)
# Table 2 / Fig 3 versions, seeds 0-9: name -> (label, shifted-run dir, no-shift-twin dir)
E4, FF = ("phase5d_mind_e4", "phase5c_mind_e3"), ("forest_full_drift", "forest_full_stationary")
MIND = {"NB1": ("NB1", *E4), "NB2": ("NB2", *E4), "NB3": ("NB3", *E4), "LinUCB": ("LinUCB", *E4),
        "Slow fade": ("NB1-Fade_987k", "phase6b2_mind_e4", "phase6b2_mind_e3"),
        "Boost every alarm": ("NB1-Ctrl_B", "phase6c_mind_e4", "phase6c_mind_e3"),
        "Wait-and-recheck rule": ("NB1-Ctrl_BR", "phase6d_mind_e4", "phase6d_mind_e3"),
        "Full model (LLM)": ("NB1-LLM_C", "phase6d_mind_e4", "phase6d_mind_e3")}
FOREST = {"NB1": ("NB1", "phase3_drift", "phase3_stationary"), "NB2": ("NB2", "phase4_drift", "phase4_stationary"),
          "NB3": ("NB3", "phase4_drift", "phase4_stationary"), "LinUCB": ("LinUCB", "phase2_drift", "phase2_stationary"),
          "Slow fade": ("NB1-Fade_1M", *FF), "Boost every alarm": ("NB1-Ctrl_B", *FF),
          "Wait-and-recheck rule": ("NB1-Ctrl_BR", *FF), "Full model (LLM)": ("NB1-LLM_C", *FF)}
# dataset -> versions, change steps, recovery CSV (adaptation time), table scale (MIND clicks, Forest thousands), change word, unit
DATA = {"MIND": dict(spec=MIND, shifts=SHIFTS, rec="phase6d_mind_e4_recovery.csv", scale=1, change="shift", unit="click rate"),
        "Forest": dict(spec=FOREST, shifts=FOREST_DRIFTS[:CHANGES], rec="forest_full_e2_recovery.csv", scale=1e3,
                       change="drift", unit="accuracy")}
FIG3 = ["NB1", "NB2", "Full model (LLM)"]  # user, Nov 25: 3 labelled lines (slow fade / rule are §6: Table 1, Fig 4)


def rewards(config, label):
    """Rewards of seeds 0-9 only (np.load is lazy; skips the other saved arrays)."""
    return [np.load(ROOT / f"results/raw/{config}/{label}_seed{s}.npz")["rewards"] for s in SEEDS]


@functools.cache
def version(dataset, name):
    """Per-seed numbers for one version (seeds 0-9): lost per change (10 x 3), whole no-shift-run reward total and rate,
    run length."""
    d = DATA[dataset]
    label, shifted_dir, plain_dir = d["spec"][name]
    runs = list(zip(rewards(shifted_dir, label), rewards(plain_dir, label)))
    return dict(lost=np.array([[clicks_lost(x, y, sh, WINDOW) for sh in d["shifts"]] for x, y in runs]),
                total=np.array([y.sum(dtype=np.int64) for _, y in runs]), rate=np.array([y.mean() for _, y in runs]),
                length=np.mean([len(y) for _, y in runs]))


def ratio(dataset, name):
    """Shifted / no-shift curve (10k trailing, of the seed means; 1.0 = no damage), cut to the shortest seed (as make_recovery)."""
    label, shifted_dir, plain_dir = DATA[dataset]["spec"][name]
    x, y = rewards(shifted_dir, label), rewards(plain_dir, label)
    end = min(map(len, x))
    return trailing_mean(np.mean([r[:end] for r in x], 0)) / trailing_mean(np.mean([r[:end] for r in y], 0))


def num(v, scale=1):
    """Thousands separator; MIND (scale 1) whole numbers, Forest (scale 1e3) one decimal; halves round up (as the log)."""
    d = 0 if scale == 1 else 1
    return f"{np.floor(v / scale * 10 ** d + 0.5) / 10 ** d:,.{d}f}"


def break_even(nb1, x):
    """Gain, cost and break-even vs NB1 (plan S1): gain = clicks saved per change, cost = whole-run reward given up,
    k = changes per 1M steps needed to pay off."""
    gain = (nb1["lost"] - x["lost"]).mean()
    cost = (nb1["total"] - x["total"]).mean()
    k = "never" if gain <= 0 else "better on both" if cost <= 0 else f"{cost / gain * 1e6 / x['length']:.2f}"
    return gain, cost, k


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    bbox = None if fig.get_layout_engine() else "tight"  # constrained figures keep their exact width (no LaTeX rescaling)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches=bbox)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches=bbox)
    plt.close(fig)


def write_table(df, name, notes, left=1):
    """CSV + booktabs LaTeX + Markdown (for review in chat); numbers come straight from the computed frame."""
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    tex = {"%": r"\%", "&": r"\&", "≥": r"$\geq$", "−": r"$-$",
           "†": r"$^\dagger$", "±": r"$\pm$", ">": r"$>$"}
    esc = lambda x: re.sub(r"-(?=\d)", r"$-$", "".join(tex.get(ch, ch) for ch in str(x)))  # noqa: E731  (minus signs)
    rows = [re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", " & ".join(esc(v) for v in r)) + r" \\" for r in df.itertuples(index=False)]
    (TAB / f"{name}.tex").write_text("\n".join([rf"\begin{{tabular}}{{{'l' * left}{'r' * (df.shape[1] - left)}}}", r"\toprule",
                                                " & ".join(map(esc, df.columns)) + r" \\", r"\midrule", *rows,
                                                r"\bottomrule", r"\end{tabular}", *(f"% {n}" for n in notes)]) + "\n")
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * df.shape[1],
          *("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)), "", *notes]
    (TAB / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ---------------- figures ----------------

def fig1():
    """Replication, base paper Figure 1 style: cumulative regret, baselines only, Forest, seeds 0-9 (D3, D9)."""
    fig, axes = plt.subplots(2, 1, figsize=(ONE, 4.0), sharex=True, sharey=True)
    for ax, kind in zip(axes, ("stationary", "drift")):
        df = pd.concat(pd.read_csv(ROOT / f"results/phase{p}_{kind}_regret.csv") for p in (2, 3, 4))
        for name in ("Random", "LinUCB", "NB3", "NB2", "NB1"):
            g = df[df.label == name].groupby("step").cum_regret
            m, s = g.mean() / 1e6, g.std() / 1e6
            c, ls, _ = STYLE[name]
            ax.plot(m.index / 1e6, m, color=c, ls=ls, lw=1.2, label=name)
            ax.fill_between(m.index / 1e6, m - s, m + s, color=c, alpha=0.2, lw=0)
        ax.set(title="Forest Cover, no drift" if kind == "stationary" else "Forest Cover, drift every 500k steps",
               ylabel="cumulative regret (millions)")
        if kind == "drift":
            for d in FOREST_DRIFTS:
                ax.axvline(d / 1e6, color="grey", lw=0.6, ls=":")
    axes[1].set_xlabel("step (millions)")
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, "fig1_replication_regret")


def fig2():
    """Architecture diagram (D12: drawn in code). Boxes are sized to their text; arrows join box edges."""
    fig, ax = plt.subplots(figsize=(ONE, 1.9))
    ax.set(xlim=(0, 10), ylim=(1.9, 5.9))
    ax.axis("off")
    boxes = {"ctx": (0.6, 5.0, "context $x_t$"), "nb1": (4.75, 5.0, "NB1, one network per arm;\nweights fade back toward\ntheir initial values"),
             "arm": (8.85, 5.0, "arm $a_t$,\nreward $r_t$"), "sur": (8.85, 2.8, "surprise\n$r_t-\\hat r_{a_t}$"),
             "ph": (5.75, 2.8, "Page–Hinkley\nalarm"), "ctl": (1.75, 2.8, "controller (rule or LLM):\nno change, recheck, or\nfade faster for a while")}
    T = {k: ax.text(x, y, text, ha="center", va="center", fontsize=6.5,
                    bbox=dict(boxstyle="round,pad=0.5", fc="#FFF1D6" if k == "ctl" else "#F2F2F2", ec="black", lw=0.8))
         for k, (x, y, text) in boxes.items()}
    for a, b, src, dst in [("ctx", "nb1", (1, .5), (0, .5)), ("nb1", "arm", (1, .5), (0, .5)), ("arm", "sur", (.5, 0), (.5, 1)),
                           ("sur", "ph", (0, .5), (1, .5)), ("ph", "ctl", (0, .5), (1, .5)), ("ctl", "nb1", (.5, 1), (.3, 0))]:
        ax.annotate("", xy=dst, xycoords=T[b], xytext=src, textcoords=T[a],
                    arrowprops=dict(arrowstyle="->", lw=0.8, shrinkA=5, shrinkB=5))
    ax.text(3.4, 3.8, "fade rate\n(on alarm)", fontsize=6.5, ha="left", va="center", color="#444444")
    save(fig, "fig2_architecture")


def fig3():
    """After a change: shifted / no-shift ratio, MIND shifts 1-3 (top) and Forest drifts 1-3 (bottom), seeds 0-9 (D5, R7).
    Three lines and a small legend in the first panel (user, Nov 25)."""
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.6), sharey="row")
    spans = {"MIND": (30_000, 200_000), "Forest": (50_000, 450_000)}
    for row, dataset in zip(axes, ("MIND", "Forest")):
        d, (before, after) = DATA[dataset], spans[dataset]
        curves = {name: ratio(dataset, name) for name in FIG3}
        for k, (ax, sh) in enumerate(zip(row, d["shifts"])):
            x = np.arange(sh - before, sh + after)
            for name, r in curves.items():
                c, ls, _ = STYLE[name]
                ax.plot((x - sh) / 1e3, r[x], color=c, ls=ls, lw=1.8 if name == "Full model (LLM)" else 1,
                        label=name.replace(" (LLM)", ""))
            ax.axhline(0.95, color="k", lw=0.6, ls=":")
            ax.axvline(0, color="grey", lw=0.6)
            ax.set_title(f"{dataset}: {d['change']} {k + 1} (step {sh / 1e6:g}M)")
        row[0].set_ylabel(f"{d['unit']}, with change\n÷ same seed without")
    axes[0, 0].legend(loc="lower right", frameon=False, fontsize=7, handlelength=1.5)
    for ax in axes[1]:
        ax.set_xlabel("steps after the change (thousands)")
    fig.tight_layout()
    save(fig, "fig3_after_a_change")


ABLATIONS = [("Forgetting\n(slow fade vs. plain NB1)", "base_fade"), ("Alarm\n(full model vs. LLM on a timer)", "alarm"),
             ("Alarm + controller\n(full model vs. slow fade)", "controller"), ("LLM judgment\n(full model vs. rule)", "llm_judgement"),
             ("Extra exploration\n(with vs. without)", "exploration")]


def fig4():
    """Ablations on MIND (seeds 0-9): per piece, clicks it saves per shift (green, mean of shifts 1-3) and clicks it costs in a
    normal week (red), seed-paired ± 2 SE; faded = not clear. Pairs are llm_report.PAIRS (A = without the piece; for
    'exploration' A has it, so the sign flips)."""
    week_steps = version("MIND", "NB1")["length"]  # steps in the real week: click rate -> clicks
    fig, ax = plt.subplots(figsize=(ONE, 3.0), layout="constrained")
    for i, (name, pair) in enumerate(ABLATIONS):
        a, b = (per_seed(v) for v in PAIRS[pair])
        sign = -1 if pair == "exploration" else 1
        for d, dy, color in ((sign * (a[:, :CHANGES] - b[:, :CHANGES]).mean(1), -0.18, "#009E73"),  # saved per shift
                             (sign * (a[:, CHANGES] - b[:, CHANGES]) * week_steps, 0.18, "#D55E00")):  # lost per week
            ax.barh(i + dy, d.mean(), height=0.34, xerr=two_se(d), color=color, alpha=1 if abs(d.mean()) > two_se(d) else 0.3,
                    error_kw={"lw": 0.8})
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(range(len(ABLATIONS)), [a[0] for a in ABLATIONS], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("clicks (error bars ± 2 SE)")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, alpha=a) for c, a in (("#009E73", 1), ("#D55E00", 1), ("grey", 0.3))],
              labels=["saved per shift", "lost per normal week", "faded = not clear"], frameon=False, ncol=3,
              loc="outside lower center", fontsize=7, handlelength=1.2, columnspacing=0.8)
    save(fig, "fig4_ablations")


def fig5():
    """Per-change losses of the LLM versions and the rule, fresh seeds 10-19 (6g): one dot per seed x change 1-3."""
    names = {"recheck_rule": "Wait-and-recheck rule", "full": "Full model (LLM)", "wait": "LLM looks later",
             "check": "LLM with category check"}
    ticks = ["Wait-and-\nrecheck rule", "Full model\n(LLM)", "LLM looks\nlater", "LLM with\ncategory check"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.4))
    rng = np.random.default_rng(0)
    for ax, (dataset, versions, shifts, unit) in zip(axes, (
            ("MIND", VERSIONS_6G, SHIFTS, "clicks lost per shift"),
            ("Forest", VERSIONS_6G_FOREST, FOREST_DRIFTS, "correct answers lost per drift (thousands)"))):
        for i, (v, name) in enumerate(names.items()):
            y = per_seed(v, versions, shifts)[:, :CHANGES].ravel() / DATA[dataset]["scale"]
            c, _, mk = STYLE[name]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(y)), y, s=9, color=c, marker=mk, alpha=0.7, lw=0)
            ax.hlines(y.mean(), i - 0.3, i + 0.3, color=c, lw=1.5)
        ax.set_xticks(range(len(names)), ticks)
        ax.set(title=f"{dataset} (seeds 10–19, changes 1–3)", ylabel=unit)
    fig.tight_layout()
    save(fig, "fig5_per_change_losses")


# ---------------- tables ----------------

def table1():
    """Replication: the paper's metric (last-100k accuracy) and total regret at the end of the run, Forest, seeds 0-9."""
    paper = {"LinUCB": "72", "NB2": "76", "NB3": "73"}
    summary = {k: pd.concat(pd.read_csv(ROOT / f"results/phase{p}_{k}_summary.csv") for p in (2, 3, 4))
               for k in ("stationary", "drift")}
    pm = lambda a: f"{100 * a.mean():.1f} ± {100 * a.std():.1f}"  # noqa: E731
    rows = []
    for name in ("Random", "LinUCB", "NB1", "NB2", "NB3"):
        s, d = (df[df.label == name] for df in summary.values())
        rows.append({"Method": name, "Paper: accuracy (%)": paper.get(name, "–"), "Ours: accuracy, no drift (%)": pm(s.last100k_acc),
                     "Ours: accuracy, with drift (%)": pm(d.last100k_acc),
                     "Total regret, no drift (M)": f"{s.final_regret.mean() / 1e6:.2f}",
                     "Total regret, with drift (M)": f"{d.final_regret.mean() / 1e6:.2f}"})
    write_table(pd.DataFrame(rows), "replication_accuracy", [  # repo only; key numbers in §3 text (user, Nov 25)
        "Forest Cover, seeds 0-9. Accuracy over the last 100k steps (the paper's measure), mean ± SD; regret summed over all 2.25M steps."])


def table2():
    """Main results, one table per dataset, seeds 0-9 (plan S1, R6, R9). † = clearly different from NB1 (seed-paired 2 x SE)."""
    mark = lambda a, b: "†" if paired_clear(a, b) else ""  # noqa: E731
    heads = {"MIND": ("Lost, shift", "Normal week (%)", "clicks lost in the 500k steps after each shift; normal week = real-week click rate"),
             "Forest": ("Lost (k), drift", "No drift (%)", "correct answers lost (thousands) in the 500k steps after each drift; "
                        "no drift = whole-run accuracy")}
    for dataset, d in DATA.items():
        lost, reward, meaning = heads[dataset]
        rec = pd.read_csv(ROOT / f"results/{d['rec']}").query("shift <= @CHANGES")
        nb1, scale, rows = version(dataset, "NB1"), d["scale"], []
        for name, (label, *_) in d["spec"].items():
            x, r = version(dataset, name), rec[rec.algorithm == label]
            row = {"Version": name}
            for j in range(CHANGES):
                row[f"{lost} {j + 1}"] = num(x["lost"][:, j].mean(), scale) + mark(x["lost"][:, j], nb1["lost"][:, j])
            row[reward] = f"{100 * x['rate'].mean():.2f}{mark(x['rate'], nb1['rate'])}"
            row["Recovery (k steps)"] = f"{'>' if not r.recovered.all() else ''}{r.duration.mean() / 1e3:.0f}"
            row["Pays off at ≥ (per 1M steps)"] = "–" if name == "NB1" else break_even(nb1, x)[2]
            rows.append(row)
        write_table(pd.DataFrame(rows), f"table{'1' if dataset == 'MIND' else '2'}_{dataset.lower()}", [
            f"{dataset}, seeds 0-9. Lost = {meaning}. Pays off at = changes per 1M steps above which the version beats NB1.",
            "† = clearly different from NB1 (seed-paired)."])


def table3():
    """The improved LLM (6g, MIND, fresh seeds 10-19): claims C1-C4 + the full model vs rule repeat. Each cell = first-named
    version minus second, mean +- 2 SE over seeds; bold = clear (seed-paired). Forest had nothing clear: one caption line,
    checked here. How the LLM used its looks goes to paper/tables/llm_behaviour.md (numbers for the text)."""
    comp = {ds: pd.read_csv(ROOT / f"results/phase6g_{ds.lower()}_components.csv").set_index(["pair", "measure"])
            for ds in DATA}
    cols = {"shift1": "Lost, shift 1", "shift2": "Lost, shift 2", "shift3": "Lost, shift 3", "e3_click_rate": "Normal week (points)"}
    rows = [("LLM looks later", "Full model", "C1_looking_later", 1), ("LLM with category check", "LLM looks later", "C2_check", 1),
            ("LLM with category check", "Wait-and-recheck rule", "C3_improved_llm_vs_rule", 1),
            ("LLM with category check", "Full model", "C4_headline_vs_6d_llm", 1),
            ("Full model (repeat of §6)", "Wait-and-recheck rule", "replication_6d", -1)]  # the logged pair is rule - full
    assert not comp["Forest"].loc[[p for _, _, p, _ in rows]].clear.any(), "Forest caption says nothing was clear"
    out = []
    for name, against, pair, sign in rows:
        row = {"Version": name, "Against": against}
        for m, head in cols.items():
            r, scale = comp["MIND"].loc[(pair, m)], 100 if m == "e3_click_rate" else 1
            fmt = ",.2f" if scale == 100 else ",.0f"
            cell = f"{sign * r['mean'] * scale:+{fmt}} ± {r['2se'] * scale:{fmt}}"
            row[head] = f"**{cell}**" if r.clear else cell
        out.append(row)
    write_table(pd.DataFrame(out), "table3_improved_llm", [
        "MIND, new seeds 10-19. Each cell = the version minus the one it is against, mean ± 2 SE; bold = clearly different (seed-paired). "
        "Lost: negative = fewer clicks lost. Normal week: positive = higher click rate.",
        "Forest: no comparison was clearly different at any drift or without drift."], left=2)
    llm_behaviour()


def llm_behaviour():
    """How the 6g LLMs used their looks (numbers for the text, not a table): final 'no change' after a real change, and how
    often the category check was chosen at real changes vs other alarms."""
    llms = {"full model": "NB1-LLM_C", "looks later": "NB1-LLM_Wait", "category check": "NB1-LLM_Check"}
    lab = {l: pd.read_csv(ROOT / f"results/phase6g_mind_e4_{l}_labels.csv", index_col=0) for l in llms.values()}
    dw = pd.read_csv(ROOT / "results/phase6g_forest_drift_drift_windows.csv").query("drift <= @CHANGES")
    check, shifts = "check_other_arms_in_3k_steps", [f"shift{k + 1}" for k in range(CHANGES)]

    def share(n, d):
        return f"{n}/{d} ({100 * n / d:.0f}%)"

    def mind(l, col, rows=shifts):  # E4 label table: count in column col / all first looks in those rows
        t = lab[l].loc[rows]
        return share(int(t[col].sum()), int(t.filter(like="first_").to_numpy().sum()))

    def forest(l, col, action):  # first look-1 alarm per drift window 1-3 (windows that alarmed)
        f = dw[(dw.label == l) & dw.alarm.notna()]
        return share(int((f[col] == action).sum()), len(f))
    calm = np.concatenate([np.load(f)["alarm_action"][np.load(f)["alarm_look"] == 1] for f in
                           sorted((ROOT / "results/raw/phase6g_forest_stationary").glob("NB1-LLM_Check_seed*.npz"))])
    lines = ["# How the LLM versions used their looks (6g, seeds 10-19; numbers for the text)", "",
             "Real change: MIND = an alarm in [shift, shift + 15k) with no alarm within 3k in the same seed's no-shift run;",
             "Forest = the first alarm in [drift - 6k, drift + 15k), drifts 1-3. Final decision = after any recheck or check.", ""]
    lines += [f"- Final decision 'no change' after a real change, {n}: MIND {mind(l, 'no_change')}, "
              f"Forest {forest(l, 'final_action', 'no_change')}" for n, l in llms.items()]
    lines += [f"- Category check chosen at the first look after a real change: MIND {mind('NB1-LLM_Check', f'first_{check}')}, "
              f"Forest {forest('NB1-LLM_Check', 'first_action', check)}",
              f"- Category check chosen at other alarms: MIND {mind('NB1-LLM_Check', f'first_{check}', ['natural'])} "
              f"(natural alarms in the shifted runs), Forest {share(int((calm == check).sum()), len(calm))} (calm runs)"]
    (TAB / "llm_behaviour.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def appendix():
    """Window vs fade trade-off on MIND (6b / 6b part 2, seeds 0-9), restyled."""
    t = pd.read_csv(ROOT / "results/phase6b2_tradeoff.csv")
    NUDGE = {"NB1-Fade_493k": (-15, 1), "NB1-Fade_10k": (-13, 1), "NB1-SW_W10k": (4, -5)}
    fig, ax = plt.subplots(figsize=(ONE, 2.6))
    # windows above 99k are left out: the dead-arm trap distorts their clicks lost (RESEARCH_LOG, 6b part 2 rule)
    for prefix, sizes, color, mk, legend in (("NB1-SW_W", ("10k", "20k", "50k", "99k"), "#E69F00", "s", "sliding window"),
                                             ("NB1-Fade_", ("10k", "20k", "50k", "100k", "197k", "493k", "987k"), "#009E73",
                                              "o", "gradual forgetting")):
        g = t.set_index("setting").loc[[prefix + s for s in sizes]]
        ax.scatter(g.clicks_lost_per_shift, 100 * g.e3_click_rate, color=color, marker=mk, s=14, label=legend)
        for size, r in zip(sizes, g.itertuples()):
            off = NUDGE.get(prefix + size, (2, 2) if mk == "o" else (2, -7))  # move labels that would overlap
            ax.annotate(size, (r.clicks_lost_per_shift, 100 * r.e3_click_rate), fontsize=6.5, xytext=off,
                        textcoords="offset points")
    n = t[t.setting == "NB1"].iloc[0]
    ax.scatter(n.clicks_lost_per_shift, 100 * n.e3_click_rate, color=STYLE["NB1"][0], marker="*", s=40, label="NB1")
    ax.set(xlabel="clicks lost per shift (MIND)", ylabel="normal-week click rate (%)")
    f = t.set_index("setting").loc["NB1-Fade_987k"]
    ax.annotate("slow fade", (f.clicks_lost_per_shift, 100 * f.e3_click_rate), xytext=(6, -22), textcoords="offset points",
                fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    save(fig, "appendix_window_vs_fade")


STEPS = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "table1": table1, "table2": table2,
         "table3": table3, "appendix": appendix}

if __name__ == "__main__":
    for step in (STEPS if sys.argv[1:] in ([], ["all"]) else sys.argv[1:]):
        STEPS[step]()
