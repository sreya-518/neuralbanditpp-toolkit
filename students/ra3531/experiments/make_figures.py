"""Figures for the paper and the README (figures/*.png), drawn from results/runs and results/tables.

Style: one categorical palette used in a fixed order (each method keeps its colour in every figure), thin lines,
light grid, legends plus direct labels where they help, two panels side by side where a comparison needs it.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, RUNS

FIG = ROOT / "figures"
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY, INK, INK2 = "#9aa0a6", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.axisbelow": True, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def runs(group):
    return pd.DataFrame([json.loads(p.read_text()) for p in sorted((RUNS / group).glob("*.json"))])


def curve(group, name):
    return np.load(RUNS / group / f"{name}_curve.npy")


# ------------------------------------------------------------------ 1. main comparison (held-out accuracy)
def fig_main():
    df = runs("main")
    rows = [("NB2", "NB2 (paper)"), ("NB3", "NB3 (paper)"), ("LinUCB", "LinUCB"), ("NB1_paper", "NB1 (paper)"),
            ("L0_NB1", "NB1, 100 units"), ("L1_+encoding", "+ multi-res. encoding"), ("L2_+cap", "+ weight cap 3"),
            ("L3_+latent_map", "+ latent label map"), ("L4_+shared_trunk_no_map", "shared trunk, no map"),
            ("NBPP_final", "NeuralBandit++")]
    rows = [r for r in rows if r[0] in set(df.config)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, setting, title in zip(axes, ["stat", "drift"], ["No drift", "Labels rotate every 500k steps"]):
        y = np.arange(len(rows))[::-1]
        for yi, (c, lab) in zip(y, rows):
            v = df[(df.config == c) & (df.setting == setting)].heldout * 100
            if v.empty:
                continue
            col = PAL[0] if c == "NBPP_final" else (PAL[1] if c in ("NB1_paper", "NB2", "NB3", "LinUCB") else GREY)
            ax.barh(yi, v.mean(), xerr=v.std() if len(v) > 1 else 0, color=col, height=0.62,
                    error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
            sd = v.std() if len(v) > 1 else 0.0
            ax.text(v.mean() + sd + 1.2, yi, f"{v.mean():.1f}", va="center", fontsize=8.5, color=INK)
        ax.axvline(92.9, color=INK2, lw=1, ls="--")
        ax.text(92.4, -0.75, "full-label ceiling 92.9", ha="right", va="center", fontsize=7.5, color=INK2)
        ax.set_xlim(0, 105); ax.set_ylim(-1.2, len(rows) - 0.4); ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("held-out accuracy (%)")
        ax.set_yticks(np.arange(len(rows))[::-1]); ax.set_yticklabels([r[1] for r in rows])
        ax.grid(axis="y", visible=False)
    fig.suptitle("From NeuralBandit to NeuralBandit++ (mean ± std over seeds)", x=0.02, y=1.04, ha="left", fontsize=12)
    fig.savefig(FIG / "fig1_main_comparison.png"); plt.close(fig)


# ------------------------------------------------------------------ 2. recovery after label drift
def rolling_from_cumsum(c, window_chunks=10, chunk=1000):
    c = np.concatenate([[0.0], c])
    return (c[window_chunks:] - c[:-window_chunks]) / (window_chunks * chunk)


def fig_drift():
    df = runs("main")
    series = [("L0_NB1", "NB1", PAL[1]), ("L3_+latent_map", "NB1 + enc. + cap + latent map", PAL[2]),
              ("L4_+shared_trunk_no_map", "shared trunk, no map", PAL[3]), ("NBPP_final", "NeuralBandit++", PAL[0])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for c, lab, col in series:
        seeds = sorted(df[(df.config == c) & (df.setting == "drift")].seed)
        if not seeds:
            continue
        R = np.mean([rolling_from_cumsum(curve("main", f"{c}__drift__{s}")) for s in seeds], 0)
        x = (np.arange(len(R)) + 10) / 1000
        axes[0].plot(x, R * 100, color=col, lw=1.6, label=lab)
        z = R[490:600]; xz = np.arange(490, 600) + 10 - 500
        axes[1].plot(xz, z * 100, color=col, lw=1.8, label=lab)
    for e in (0.5, 1.0, 1.5, 2.0):
        axes[0].axvline(e, color=GREY, lw=0.8, ls=":")
    axes[0].set_xlabel("steps (millions)"); axes[0].set_ylabel("online accuracy, 10k window (%)")
    axes[0].set_title("Whole run", loc="left", fontsize=11); axes[0].set_ylim(0, 100)
    axes[1].axvline(0, color=GREY, lw=0.8, ls=":")
    axes[1].set_xlabel("thousands of steps after the first drift"); axes[1].set_title("Zoom on the first drift", loc="left", fontsize=11)
    axes[1].set_ylim(0, 100)
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.savefig(FIG / "fig2_drift_recovery.png"); plt.close(fig)


# ------------------------------------------------------------------ 3. remove-one ablation
def fig_ablation():
    df = runs("main")
    final = df[df.config == "NBPP_final"]
    rows = [("A_no_encoding", "- multi-res. encoding"), ("L3_+latent_map", "- shared trunk (per-arm nets)"),
            ("A_no_compl_loss", "- complementary loss"), ("A_no_cap", "- weight cap (30)"),
            ("A_no_label_smoothing", "- label smoothing"), ("A_no_lr_decay", "- lr decay"),
            ("A_no_explore_schedule", "- exploration schedule"), ("L4_+shared_trunk_no_map", "- latent label map")]
    rows = [r for r in rows if r[0] in set(df.config)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, setting, title in zip(axes, ["stat", "drift"], ["No drift", "Label drift"]):
        base = final[final.setting == setting].heldout.mean() * 100
        y = np.arange(len(rows))[::-1]
        for yi, (c, lab) in zip(y, rows):
            v = df[(df.config == c) & (df.setting == setting)].heldout * 100
            if v.empty:
                continue
            d = v.mean() - base
            ax.barh(yi, d, color=PAL[7] if d < -0.5 else GREY, height=0.6)
            ax.text(d - 0.4 if d < 0 else d + 0.4, yi, f"{d:+.1f}", va="center", ha="right" if d < 0 else "left", fontsize=8.5)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(f"{title} (NeuralBandit++ = {base:.1f}%)", loc="left", fontsize=11)
        ax.set_xlabel("change in held-out accuracy (points)")
        ax.set_yticks(np.arange(len(rows))[::-1]); ax.set_yticklabels([r[1] for r in rows]); ax.grid(axis="y", visible=False)
    lo = min(ax.get_xlim()[0] for ax in axes)
    for ax in axes:
        ax.set_xlim(lo - 3, 3)
    fig.suptitle("Removing one component at a time", x=0.02, y=1.04, ha="left", fontsize=12)
    fig.savefig(FIG / "fig3_ablation.png"); plt.close(fig)


# ------------------------------------------------------------------ 4. Track 8 with simulated tools
def fig_track8():
    df = runs("track8")
    cfgs = [("shared_thompson", "shared map, Thompson (earlier method)", PAL[3]),
            ("hybrid_ucb", "hybrid maps + UCB, no re-probing", PAL[2]), ("FINAL", "FINAL: + re-probing", PAL[0])]
    scen = [("stat", "no drift"), ("env", "labels rotate"), ("tool", "expert tool renamed"), ("both", "both")]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.25
    for j, (c, lab, col) in enumerate(cfgs):
        for i, (s, _) in enumerate(scen):
            base = df[(df.config == "no_map") & (df.scenario == s)].cum_net.mean()
            v = (df[(df.config == c) & (df.scenario == s)].cum_net / base - 1) * 100
            if v.empty:
                continue
            ax.bar(i + (j - 1) * w, v.mean(), w * 0.9, yerr=v.std(), color=col, label=lab if i == 0 else None,
                   error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
            off = (v.std() if len(v) > 1 else 0) + 0.3
            ax.text(i + (j - 1) * w, v.mean() + (off if v.mean() >= 0 else -off), f"{v.mean():+.1f}", ha="center",
                    va="bottom" if v.mean() >= 0 else "top", fontsize=7.5)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels([s[1] for s in scen])
    ax.set_ylabel("cumulative net reward vs. no map (%)"); ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(FIG / "fig4_track8_tools.png"); plt.close(fig)


# ------------------------------------------------------------------ 5. real LLM tool
def fig_llm():
    from neuralbandit_pp.llm.tools import llm_accuracy
    from neuralbandit_pp.data import load_stream
    _, y, _, _ = load_stream("paper")
    bank = np.load(ROOT / "results" / "tool_bank.npz"); y7 = y[bank["pool"][:50000]] + 1
    f1, f2 = ROOT / "results" / "llm_results.csv", ROOT / "results" / "llm_results2.csv"
    acc = [("zero-\nshot", llm_accuracy(f1, "zs", y7)), ("RAG v1", llm_accuracy(f1, "rag", y7)),
           ("RAG v2\n(better\nretrieval)", llm_accuracy(f2, "rag2", y7)),
           ("RAG v2\nrenamed,\nread\nnaively", float(np.mean((pd.read_csv(f2).query("version=='rag2_v2'").answer_number.values)
                                                        == y7[25000:]))),
           ("RAG v2\nrenamed,\ntranslated", llm_accuracy(f2, "rag2_v2", y7))]
    df = runs("llm")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw=dict(width_ratios=[1.1, 1.35]))
    ax = axes[0]
    cols = [GREY, PAL[2], PAL[0], PAL[7], PAL[0]]
    for i, ((lab, a), c) in enumerate(zip(acc, cols)):
        ax.bar(i, a * 100, 0.62, color=c); ax.text(i, a * 100 + 1.5, f"{a * 100:.1f}", ha="center", fontsize=8.5)
    ax.axhline(48.8, color=INK2, lw=0.8, ls="--")
    ax.text(-0.45, 96, "dashed line: always guessing the most common class (48.8%)", fontsize=7.5, color=INK2, ha="left")
    ax.set_xticks(range(len(acc))); ax.set_xticklabels([a[0] for a in acc], fontsize=8); ax.set_ylim(0, 100)
    ax.set_ylabel("accuracy on 50k plots (%)"); ax.set_title("Claude Haiku 5.5 as a tool", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    series = [("own_only", "own network only", PAL[1]), ("llm_only_naive", "always call LLM (naive)", PAL[7]),
              ("router_no_map", "router, no map", PAL[3]), ("router_FINAL", "router, FINAL", PAL[0]),
              ("llm_only_FINALmaps", "always call LLM + FINAL maps", PAL[2])]
    for c, lab, col in series:
        sub = df[(df.config == c) & (df.scenario == "change") & (df.rag == "rag2") & (df.cost == 0.05) & (df.replay == 0)]
        if sub.empty:
            continue
        C = np.mean([curve("llm", f"{c}__{s}__change__rag2__c0.05__r0") for s in sub.seed], 0)
        rate = np.diff(np.concatenate([[0.0], C])) / 250
        k = 8
        sm = np.convolve(rate, np.ones(k) / k, mode="valid")
        ax.plot((np.arange(len(sm)) + k) * 250 / 1000, sm, color=col, lw=1.6, label=lab)
    ax.axvline(25, color=GREY, lw=0.8, ls=":"); ax.text(28, 0.45, "LLM prompt renumbered\nat 25k plots", fontsize=8, color=INK2)
    ax.set_xlabel("thousands of plots"); ax.set_ylabel("net reward per step (2k window)"); ax.set_ylim(-0.1, 1.0)
    ax.set_title("Agent with a real LLM tool (cost 0.05 per call)", loc="left", fontsize=11)
    ax.legend(fontsize=8, loc="lower left")
    fig.savefig(FIG / "fig5_llm_tool.png"); plt.close(fig)


# ------------------------------------------------------------------ 6. second data set: EV battery faults
def fig_ev():
    df = runs("ev")
    ref = json.loads((ROOT / "results" / "tables" / "ev_reference.json").read_text())
    rows = [("NB2", "NB2 (paper)"), ("NB3", "NB3 (paper)"), ("LinUCB", "LinUCB"), ("NB1_paper", "NB1 (paper)"),
            ("NBPP_paper_encoding", "NeuralBandit++, paper encoding"), ("NBPP_no_map", "NeuralBandit++, no map"),
            ("NBPP_final", "NeuralBandit++")]
    panels = [("stat", "heldout_macro_f1", "No drift", "held-out macro-F1 (x100), 200 unseen vehicles", "random_forest"),
              ("drift", "heldout_macro_f1", "Labels rotate every 125k steps", "held-out macro-F1 (x100)", "random_forest"),
              ("chem", "heldout_acc_NCM", "New chemistry: LFP packs, then NCM packs", "held-out accuracy on NCM vehicles (%)", None)]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7), sharey=True)
    for ax, (setting, col, title, xl, refkey) in zip(axes, panels):
        y = np.arange(len(rows))[::-1]
        for yi, (c, lab) in zip(y, rows):
            v = df[(df.config == c) & (df.setting == setting)][col] * 100
            colr = PAL[0] if c == "NBPP_final" else (PAL[1] if c in ("NB1_paper", "NB2", "NB3", "LinUCB") else GREY)
            ax.barh(yi, v.mean(), xerr=v.std(), color=colr, height=0.62, error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
            ax.text(v.mean() + v.std() + 1.2, yi, f"{v.mean():.1f}", va="center", fontsize=8.5)
        if refkey:
            ax.axvline(ref[refkey]["macro_f1"] * 100, color=INK2, lw=0.9, ls="--")
            ax.text(2, -1.0, f"dashed: random forest with full labels ({ref[refkey]['macro_f1']*100:.1f})", fontsize=7.5, color=INK2)
        else:
            ax.axvline(ref["majority"]["acc"] * 100, color=INK2, lw=0.9, ls=":")
            ax.text(2, -1.0, f"dotted: always 'normal' ({ref['majority']['acc']*100:.1f}%)", fontsize=7.5, color=INK2)
        ax.set_xlim(0, 108); ax.set_ylim(-1.4, len(rows) - 0.4)
        ax.set_title(title, loc="left", fontsize=10.5); ax.set_xlabel(xl, fontsize=9)
        ax.set_yticks(np.arange(len(rows))[::-1]); ax.set_yticklabels([r[1] for r in rows]); ax.grid(axis="y", visible=False)
    fig.suptitle("Second data set: EV battery-pack fault diagnosis (CH-BatteryGen, 1,000 vehicles), same method and settings",
                 x=0.02, y=1.04, ha="left", fontsize=11.5)
    fig.savefig(FIG / "fig6_ev_battery.png"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    for f in (fig_main, fig_drift, fig_ablation, fig_track8, fig_llm, fig_ev):
        try:
            f(); print("ok", f.__name__)
        except Exception as e:                                   # a figure whose runs are missing is skipped
            print("skipped", f.__name__, type(e).__name__, e)
