"""LLM controller reports (plan phase-6d.md §2, §7.5). No experiments; only `repeat` calls the API.
  cost <cache_subdir>...   : calls, tokens, dollars, seconds, null share, action/label counts per (model, effort); total spend
  runs <config> <label>... : per run looks, first looks, rechecks, boosts, skipped looks, boosted share of steps, mean reward
  labels <e4_config> <e3_config> <label> --shifts ... : E4 label table (shift vs natural alarms) -> results/<e4_config>_labels.csv
  drift_windows <stationary_config> <drift_config> <label>... : Forest per-drift rows (6g F-G4) -> results/<drift_config>_drift_windows.csv
  components [6e|6g|6g_forest] : seed-paired comparisons (A minus B, clicks lost per shift and E3 click rate) -> results/phase6e_components.csv
               (6e §3, default) or results/phase6g_mind_components.csv (plan phase-6g-category-check.md §7.4, seeds 10-19)
  repeat <cache_subdir> [--n 20] [--model M] : re-ask n cached questions once, print how often the action matches
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import clicks_lost, two_se  # noqa: E402
from llm import client  # noqa: E402

RECHECK, CHECK = client.RECHECK, client.CHECK


def load(config, label):
    return {int(f.stem.rsplit("seed", 1)[1]): dict(np.load(f)) for f in sorted((ROOT / f"results/raw/{config}").glob(f"{label}_seed*.npz"))}


def cost(a):
    df = pd.DataFrame([e for s in a.subdirs for e in client.entries(client.CACHE / s)])
    df["null"] = df.answer.isna()
    df["action"] = df.answer.map(lambda x: x and x["action"])
    df["label"] = df.answer.map(lambda x: x and x["label"])
    for (m, e), g in df.groupby(["model", "effort"]):
        print(f"{m} effort={e}: calls={len(g)} input_tokens mean={g.input_tokens.mean():.0f} median={g.input_tokens.median():.0f} "
              f"output_tokens mean={g.output_tokens.mean():.0f} median={g.output_tokens.median():.0f} cost/call=${g.cost.mean():.4f} "
              f"seconds/call={g.seconds.mean():.1f} total=${g.cost.sum():.3f} null_share={g['null'].mean():.1%}")
        print("  actions:", g.action.value_counts().to_dict(), "\n  labels:", g.label.value_counts().to_dict())
    print(f"total logged spend over all of results/llm_cache: ${client.spent():.3f} (stop at ${client.CAP})")


def runs(a):
    rows = []
    for l in a.labels:
        for s, d in load(a.config, l).items():
            look = d["alarm_look"]
            rows.append({"label": l, "seed": s, "looks": len(look), "first_looks": int((look == 1).sum()),
                         "rechecks": int((d["alarm_action"][look == 1] == RECHECK).sum()),
                         "checks": int((d["alarm_action"][look == 1] == CHECK).sum()),  # 6g; each leads to one look 2
                         "boosts": int(np.isfinite(d["alarm_rho"]).sum()),
                         "explores": int((np.isfinite(d["alarm_gamma"]) & (d["alarm_action"] != CHECK)).sum())
                         if "alarm_gamma" in d else 0,  # 6e (6g checks counted apart)
                         "skipped_looks": int(d["skipped_looks"]),
                         "boosted_share": np.minimum(d["alarm_length"], len(d["rewards"]) - d["alarm_steps"]).sum() / len(d["rewards"]),
                         "mean_reward": d["rewards"].mean()})
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False), "\n\nper-label means:")
    print(df.drop(columns="seed").groupby("label").mean().round(4).to_string())


def labels(a):
    rows, e3s = [], load(a.e3_config, a.label)
    for s, d in load(a.e4_config, a.label).items():
        e3 = e3s[s]["alarm_at"] if "alarm_at" in e3s[s] else e3s[s]["alarm_steps"]  # alarm steps on both sides (6g R10)
        at = d["alarm_at"] if "alarm_at" in d else d["alarm_steps"]  # 6g R10: the alarm's own step (= decision step before 6g)
        es = list(zip(at, d["alarm_look"], d["alarm_action"], d["alarm_label"]))
        for i, (t, look, act, lab) in enumerate(es):
            if look != 1:
                continue
            fin = es[i + 1] if act in (RECHECK, CHECK) and i + 1 < len(es) and es[i + 1][1] == 2 else es[i]  # look 2 if rechecked
            hit = [k for k, sh in enumerate(a.shifts) if 0 <= t - sh < 15_000 and not (abs(e3 - t) <= 3_000).any()]
            rows.append({"row": f"shift{hit[0] + 1}" if hit else "natural", "seed": s, "label": fin[3], "action": fin[2],
                         "first": act})
    df = pd.DataFrame(rows)
    out = pd.concat([pd.crosstab(df.row, df.label), pd.crosstab(df.row, df.action),
                     pd.crosstab(df.row, df["first"]).add_prefix("first_")], axis=1)
    out = out.reindex([f"shift{k + 1}" for k in range(len(a.shifts))] + ["natural"]).fillna(0).astype(int)
    stem = f"{a.e4_config}_{a.label}" if a.e4_config.startswith("phase6g") else a.e4_config  # 6g: three LLM versions per config
    out.to_csv(ROOT / f"results/{stem}_labels.csv")
    print(out.to_string())


VERSIONS = {  # name: (label, E3 dir, E4 dir)
    "full": ("NB1-LLM_C", "phase6d_mind_e3", "phase6d_mind_e4"),
    "explore": ("NB1-LLM_Explore", "phase6e_mind_e3", "phase6e_mind_e4"),
    "noforget": ("NB1-LLM_NoForget", "phase6e_mind_e3", "phase6e_mind_e4"),
    "schedule": ("NB1-LLM_noDetector", "phase6d_detector_e3", "phase6d_detector_e4"),
    "recheck_rule": ("NB1-Ctrl_BR", "phase6d_mind_e3", "phase6d_mind_e4"),
    "slow_fade": ("NB1-Fade_987k", "phase6b2_mind_e3", "phase6b2_mind_e4"),
    "nb1": ("NB1", "phase5c_mind_e3", "phase5d_mind_e4"),
}
PAIRS = {"forgetting_headline": ("noforget", "explore"), "forgetting_vs_full": ("noforget", "full"), "exploration": ("explore", "full"),
         "alarm": ("schedule", "full"), "llm_judgement": ("recheck_rule", "full"), "controller": ("slow_fade", "full"),
         "base_fade": ("nb1", "slow_fade")}
SHIFTS, WINDOW = [300_000, 1_000_000, 1_500_000], 500_000
# 6g (plan phase-6g-category-check.md §3, §7.4, G11): every version on fresh seeds 10-19 in phase6g_mind_{e3,e4}
G = ("phase6g_mind_e3", "phase6g_mind_e4")
VERSIONS_6G = {"full": ("NB1-LLM_C", *G), "wait": ("NB1-LLM_Wait", *G), "check": ("NB1-LLM_Check", *G),
               "recheck_rule": ("NB1-Ctrl_BR", *G), "slow_fade": ("NB1-Fade_987k", *G), "nb1": ("NB1", *G)}
PAIRS_6G = {"C1_looking_later": ("wait", "full"), "C2_check": ("check", "wait"), "C3_improved_llm_vs_rule": ("check", "recheck_rule"),
            "C4_headline_vs_6d_llm": ("check", "full"), "replication_6d": ("recheck_rule", "full"),
            "check_vs_nb1": ("check", "nb1"), "full_vs_nb1": ("full", "nb1"), "wait_vs_nb1": ("wait", "nb1"),
            "slow_fade_vs_nb1": ("slow_fade", "nb1"), "check_vs_slow_fade": ("check", "slow_fade")}
# 6g Forest (Forest execution plan, Nov 23): E1 stationary twin vs E2 drift every 500k; drift 4 is 250k (the run ends), reported only;
# the last column is whole-run stationary accuracy (the Forest pre-registration)
F = ("phase6g_forest_stationary", "phase6g_forest_drift")
VERSIONS_6G_FOREST = {**{k: (v[0], *F) for k, v in VERSIONS_6G.items()}, "slow_fade": ("NB1-Fade_1M", *F)}
FOREST_DRIFTS = [500_000, 1_000_000, 1_500_000, 2_000_000]
COMPONENTS = {  # setup: versions, pairs, shifts, output stem, column names
    "6e": (VERSIONS, PAIRS, SHIFTS, "phase6e", ["shift1", "shift2", "shift3", "e3_click_rate"]),
    "6g": (VERSIONS_6G, PAIRS_6G, SHIFTS, "phase6g_mind", ["shift1", "shift2", "shift3", "e3_click_rate"]),
    "6g_forest": (VERSIONS_6G_FOREST, PAIRS_6G, FOREST_DRIFTS, "phase6g_forest",
                  ["drift1", "drift2", "drift3", "drift4", "stationary_acc"])}


def per_seed(v, versions=VERSIONS, shifts=SHIFTS):  # (seeds, len(shifts) + 1): clicks lost per shift, no-shift twin's mean reward
    label, e3, e4 = versions[v]
    r3, r4 = load(e3, label), load(e4, label)
    if len(r3) < 10 or set(r3) != set(r4):
        return None
    return np.array([[clicks_lost(r4[s]["rewards"], r3[s]["rewards"], x, WINDOW) for x in shifts] + [r3[s]["rewards"].mean()]
                     for s in sorted(r3)])


def components(a):
    versions, pairs, shifts, out, cols = COMPONENTS[a.setup]
    data, rows = {v: per_seed(v, versions, shifts) for v in versions}, []
    for name, (x, y) in pairs.items():
        if data[x] is None or data[y] is None:
            print(f"skipped {name}: runs not found for {[v for v in (x, y) if data[v] is None]}")
            continue
        d = data[x] - data[y]
        for k, col in enumerate(cols):
            m, se2 = d[:, k].mean(), two_se(d[:, k])
            rows.append({"pair": name, "A_minus_B": f"{x} - {y}", "measure": col, "mean": m, "2se": se2, "clear": abs(m) > se2})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/{out}_components.csv", index=False)
    print(df.round(4).to_string(index=False))


def final_look(look, i):
    """Index of look 1 at i's final decision: the next entry if it is a look 2 (a recheck or check), else i itself.
    Not matched by alarm step: runs before 6g log the decision step, which differs by 3k for a recheck (fixed Nov 30)."""
    return i + 1 if i + 1 < len(look) and look[i + 1] == 2 else i


def drift_windows(a):
    """Forest per-drift rows (plan F-G4, R4): per seed x drift, the first look-1 alarm with alarm_at in [drift - 6k, drift + 15k), its
    first and final action and label, steps from the drift to the first boost in its window, and answers lost in the drift window."""
    cfg = yaml.safe_load(open(ROOT / f"configs/{a.drift_config}.yaml"))
    drifts = list(range(cfg["drift_every"], cfg["steps"], cfg["drift_every"]))
    rows = []
    for l in a.labels:
        r1, r2 = load(a.stationary_config, l), load(a.drift_config, l)
        for s, d in r2.items():
            st, lk = d["alarm_steps"], d["alarm_look"]
            at = d["alarm_at"] if "alarm_at" in d else st  # runs before 6g: alarm step = decision step
            act, lab, rho = d["alarm_action"], d["alarm_label"], d["alarm_rho"]
            for k, sh in enumerate(drifts):
                first = np.flatnonzero((lk == 1) & (at >= sh - 6_000) & (at < sh + 15_000))
                b = st[np.isfinite(rho) & (st >= sh) & (st < sh + cfg["drift_every"])]  # boosts in this drift's window
                row = {"label": l, "seed": s, "drift": k + 1, "alarm": len(first) > 0,
                       "first_boost_delay": int(b[0] - sh) if len(b) else np.nan,  # NaN = no boost before the next drift
                       "lost": clicks_lost(d["rewards"], r1[s]["rewards"], sh, cfg["drift_every"])}
                if len(first):
                    i = first[0]
                    j = final_look(lk, i)
                    row.update(alarm_at=int(at[i]), delay=int(at[i] - sh), first_action=act[i] or "rule",
                               final_action=act[j] or ("boost" if np.isfinite(rho[j]) else "no_change"), final_label=lab[j])
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/{a.drift_config}_drift_windows.csv", index=False)
    d13 = df[df.drift <= 3]
    print(df.groupby("label").agg(windows=("seed", "size"), alarmed=("alarm", "sum"),
                                  first_no_change=("first_action", lambda x: int((x == "no_change").sum())),
                                  boosted_15k=("first_boost_delay", lambda x: int((x < 15_000).sum())),
                                  boosted_window=("first_boost_delay", lambda x: int(x.notna().sum()))).to_string())
    print("drifts 1-3 only, answers lost (mean):", d13.groupby("label").lost.mean().round(0).to_dict())


def repeat(a):
    es = [e for e in client.entries(client.CACHE / a.subdir) if e["answer"]]
    pick = np.random.default_rng(0).choice(len(es), min(a.n, len(es)), replace=False)  # fixed seed 0
    out = client.CACHE / (a.subdir + "_repeat" + (f"_{a.model}" if a.model else "")) / "repeat.jsonl"
    same = 0
    for i in pick:
        e = es[i]
        cfg = {"model": a.model or e["model"], "effort": e["effort"], "prompt": e["prompt"]}
        ans = client.ask(cfg, e["input"], out, use_cache=False)
        same += bool(ans) and ans["action"] == e["answer"]["action"]
    print(f"same action: {same}/{len(pick)}")


def main():  # phase-6f R1: importable (scripts/make_paper.py)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("cost"); c.add_argument("subdirs", nargs="+"); c.set_defaults(f=cost)
    r = sub.add_parser("runs"); r.add_argument("config"); r.add_argument("labels", nargs="+"); r.set_defaults(f=runs)
    b = sub.add_parser("labels"); b.add_argument("e4_config"); b.add_argument("e3_config"); b.add_argument("label")
    b.add_argument("--shifts", type=int, nargs="+", required=True); b.set_defaults(f=labels)
    m = sub.add_parser("components"); m.add_argument("setup", nargs="?", default="6e", choices=list(COMPONENTS)); m.set_defaults(f=components)
    w = sub.add_parser("drift_windows"); w.add_argument("stationary_config"); w.add_argument("drift_config"); w.add_argument("labels", nargs="+")
    w.set_defaults(f=drift_windows)
    q = sub.add_parser("repeat"); q.add_argument("subdir"); q.add_argument("--n", type=int, default=20)
    q.add_argument("--model"); q.set_defaults(f=repeat)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
