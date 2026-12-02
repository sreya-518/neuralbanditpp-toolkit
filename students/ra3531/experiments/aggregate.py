"""Collects results/runs/*/*.json into tables (results/tables/*.csv and *.md): mean +- std over seeds."""
import json
import numpy as np
import pandas as pd
from common import ROOT, RUNS

OUT = ROOT / "results" / "tables"


def load(group):
    rows = [json.loads(p.read_text()) for p in sorted((RUNS / group).glob("*.json"))]
    return pd.DataFrame(rows)


def summarise(df, keys, cols):
    g = df.groupby(keys)
    out = g[cols].agg(["mean", "std"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out["n_seeds"] = g.size()
    return out.reset_index()


def fmt(m, s, scale=1.0, digits=1):
    return f"{m * scale:.{digits}f} ± {0 if np.isnan(s) else s * scale:.{digits}f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = []
    if (RUNS / "main").exists():
        df = load("main")
        s = summarise(df, ["config", "setting"], ["heldout", "tail", "cum_reward", "adaptation_steps", "us_per_step"])
        s["params"] = s.config.map(df.groupby("config").params.first())
        s.to_csv(OUT / "main.csv", index=False)
        order = ["NB1_paper", "NB2", "NB3", "LinUCB", "L0_NB1", "L1_+encoding", "L2_+cap", "L3_+latent_map",
                 "L4_+shared_trunk_no_map", "NBPP_final", "A_no_encoding", "A_no_compl_loss", "A_no_cap",
                 "A_no_label_smoothing", "A_no_lr_decay", "A_no_explore_schedule"]
        md.append("## Main table (held-out accuracy %, cumulative reward in millions, adaptation steps)\n")
        md.append("| method | seeds | held-out (stat) | held-out (drift) | cum. reward stat | cum. reward drift | adaptation steps | µs/step | parameters |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for c in order:
            a = s[(s.config == c) & (s.setting == "stat")]; b = s[(s.config == c) & (s.setting == "drift")]
            if a.empty and b.empty:
                continue
            g = lambda d, col, sc=100, dg=1: fmt(d[col + "_mean"].iloc[0], d[col + "_std"].iloc[0], sc, dg) if not d.empty else "-"
            md.append(f"| {c} | {int((a if not a.empty else b).n_seeds.iloc[0])} | {g(a,'heldout')} | {g(b,'heldout')} | "
                      f"{g(a,'cum_reward',1e-6,3)} | {g(b,'cum_reward',1e-6,3)} | {g(b,'adaptation_steps',1,0)} | "
                      f"{g(a,'us_per_step',1,1)} | {int((a if not a.empty else b).params.iloc[0]):,} |")
        md.append("\nAdaptation steps = steps after each drift until the 2k-step rolling accuracy is back to 90% of its own "
                  "pre-drift level (200000 = never). Not meaningful for the two ablations that collapse "
                  "(no complementary loss, no cap): they recover quickly to an already very low level.")
        fd = s[s.setting == "featuredrift"]
        if not fd.empty:
            md.append("\nFeature drift (not a relabelling - limit of the latent map):")
            for _, r in fd.iterrows():
                md.append(f"- {r.config}: held-out {fmt(r.heldout_mean, r.heldout_std, 100)}, cum. reward {r.cum_reward_mean/1e6:.3f}M")
    if (RUNS / "track8").exists():
        df = load("track8")
        s = summarise(df, ["scenario", "config"], ["cum_net", "tail_acc", "strong_tool_use", "strong_tool_use_after_rename", "triggers"])
        s.to_csv(OUT / "track8.csv", index=False)
        md.append("\n## Track 8, simulated tools (cumulative net reward in thousands)\n")
        cfgs = ["no_map", "shared_thompson", "shared_ucb", "hybrid_ucb", "pertool_ucb_reprobe", "agreement", "FINAL"]
        md.append("| config | stat | env | tool | both | strong-tool use after rename |")
        md.append("|---|---|---|---|---|---|")
        for c in cfgs:
            cells = []
            for sc in ["stat", "env", "tool", "both"]:
                r = s[(s.config == c) & (s.scenario == sc)]
                cells.append(fmt(r.cum_net_mean.iloc[0], r.cum_net_std.iloc[0], 1e-3, 1) if not r.empty else "-")
            r = s[(s.config == c) & (s.scenario == "tool")]
            use = f"{r.strong_tool_use_after_rename_mean.iloc[0]:.2f}" if not r.empty else "-"
            md.append(f"| {c} | " + " | ".join(cells) + f" | {use} |")
    if (RUNS / "llm").exists():
        df = load("llm")
        s = summarise(df, ["rag", "cost", "replay", "scenario", "config"],
                      ["cum_net", "first_5k", "second_half", "acc_last_10k", "llm_use_first_half", "llm_use_after_change", "triggers"])
        s.to_csv(OUT / "llm.csv", index=False)
        md.append("\n## Track 8, real LLM tool (50k fresh plots; cumulative net reward in thousands)\n")
        md.append("| RAG | cost | replay | config | change | no change | first 5k (change) | acc. last 10k (change) | LLM use after change |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for (rag, cost, rep, cfg), _ in s.groupby(["rag", "cost", "replay", "config"]):
            a = s[(s.rag == rag) & (s.cost == cost) & (s.replay == rep) & (s.config == cfg) & (s.scenario == "change")]
            b = s[(s.rag == rag) & (s.cost == cost) & (s.replay == rep) & (s.config == cfg) & (s.scenario == "nochange")]
            if a.empty:
                continue
            md.append(f"| {rag} | {cost} | {rep} | {cfg} | {fmt(a.cum_net_mean.iloc[0], a.cum_net_std.iloc[0], 1e-3, 2)} | "
                      f"{fmt(b.cum_net_mean.iloc[0], b.cum_net_std.iloc[0], 1e-3, 2) if not b.empty else '-'} | "
                      f"{a.first_5k_mean.iloc[0]:.0f} | {a.acc_last_10k_mean.iloc[0]:.3f} | {a.llm_use_after_change_mean.iloc[0]:.2f} |")
    if (RUNS / "ev").exists():
        df = load("ev")
        s = summarise(df, ["config", "setting"], ["heldout", "heldout_macro_f1", "heldout_acc_NCM", "heldout_acc_LFP",
                                                  "cum_reward", "adaptation_steps"])
        s.to_csv(OUT / "ev_battery.csv", index=False)
        md.append("\n## Second data set: EV battery-pack fault diagnosis (CH-BatteryGen, 1,000 vehicles, 4 classes; "
                  "held-out = 200 unseen vehicles)\n")
        md.append("Held-out accuracy (%) and macro-F1 (x100) over the 4 classes (80% of segments are 'normal'). "
                  "drift = labels rotate every 125k steps; chem = 250k steps on LFP packs, then 250k on NCM packs.\n")
        md.append("| method | acc. stat | F1 stat | acc. drift | F1 drift | acc. chem (NCM / LFP) | steps to recover: drift | chem |")
        md.append("|---|---|---|---|---|---|---|---|")
        for c in ["NB1_paper", "NB2", "NB3", "LinUCB", "NBPP_paper_encoding", "NBPP_no_map", "NBPP_final"]:
            g = {st: s[(s.config == c) & (s.setting == st)] for st in ("stat", "drift", "chem")}
            if any(v.empty for v in g.values()):
                continue
            v = lambda st, col, sc=100: fmt(g[st][col + "_mean"].iloc[0], g[st][col + "_std"].iloc[0], sc)
            md.append(f"| {c} (n={g['stat'].n_seeds.iloc[0]}) | {v('stat', 'heldout')} | {v('stat', 'heldout_macro_f1')} | "
                      f"{v('drift', 'heldout')} | {v('drift', 'heldout_macro_f1')} | "
                      f"{g['chem'].heldout_acc_NCM_mean.iloc[0]*100:.1f} / {g['chem'].heldout_acc_LFP_mean.iloc[0]*100:.1f} | "
                      f"{g['drift'].adaptation_steps_mean.iloc[0]:,.0f} | {g['chem'].adaptation_steps_mean.iloc[0]:,.0f} |")
        ref = OUT / "ev_reference.json"
        if ref.exists():
            r = json.loads(ref.read_text())
            md.append(f"\nReference (full labels, same features): random forest {r['random_forest']['acc']*100:.1f}% (macro-F1 "
                      f"{r['random_forest']['macro_f1']*100:.1f}); trained on LFP only and tested on NCM: {r['rf_LFP_to_NCM']['acc']*100:.1f}% "
                      f"(macro-F1 {r['rf_LFP_to_NCM']['macro_f1']*100:.1f}); always 'normal': {r['majority']['acc']*100:.1f}%.")
    if (RUNS / "routing").exists():
        rows = [json.loads(p.read_text()) for p in sorted((RUNS / "routing").glob("*.json"))]
        for src in sorted({r["source"] for r in rows}):
            md.append(f"\n## Track 8 with real LLMs at scale: routing on saved answers ({src})\n")
            md.append("Net reward per prompt = correct - price (most expensive model costs LAMBDA). Online router: mean ± std over seeds; "
                      "'after' = from the silent downgrade of the strongest model (middle of the stream) on.\n")
            md.append("| LAMBDA | scenario | online router | ...after downgrade | best fixed model | offline router (full labels, frozen) | ...after downgrade | random | oracle |")
            md.append("|---|---|---|---|---|---|---|---|---|")
            for lam in sorted({r["lam"] for r in rows if r["source"] == src}):
                for sc in ("stat", "downgrade"):
                    o = [r for r in rows if r["source"] == src and r["lam"] == lam and r["scenario"] == sc and r["config"] == "router"]
                    b = [r for r in rows if r["source"] == src and r["lam"] == lam and r["scenario"] == sc and r["config"] == "baselines"]
                    if not o or not b:
                        continue
                    b = b[0]; m = lambda k: (np.mean([r[k] for r in o]), np.std([r[k] for r in o], ddof=1) if len(o) > 1 else 0.0)
                    aft = fmt(*m("net_after_t0"), 1, 3) if sc == "downgrade" else "-"
                    md.append(f"| {lam} | {sc} | {fmt(*m('net_reward'), 1, 3)} (n={len(o)}) | {aft} | {b['best_fixed_in_hindsight']:.3f} | "
                              f"{b['offline_router_full_labels']:.3f} | {'-' if b['offline_router_after_t0'] is None else round(b['offline_router_after_t0'], 3)} | "
                              f"{b['random']:.3f} | {b['oracle']:.3f} |")
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
