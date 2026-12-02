"""
analysis.py
Post-hoc analysis of the logs in results/ written by run.py (no re-running needed).

1. Adaptation after each drift: steps until the trailing accuracy is back to `--ratio` x its pre-change
   level (censored at the end of the regime), depth of the drop, and reward lost. In recurring drift
   the changes are split into NEW regimes and REVISITS (where a model library should help).
2. Detector quality, for agents that log alarms (`events`): delay, missed changes, false alarms.
3. --replay ALGO: replays the CUSUM detector over saved reward logs of ALGO (loss = 1 - reward) for a grid
   of (slack, threshold) to tune it offline with the true change points.

  python analysis.py --steps 2250000 --drift_every 500000                         # paper's drift
  python analysis.py --steps 2250000 --drift_every 250000 --shifts 0,1,2          # recurring drift
  python analysis.py --steps 2250000 --drift_every 250000 --shifts 0,1,2 --replay nb2
"""
import argparse
import glob
import os

import numpy as np

N_ARMS = 7
ALL_ALGOS = ["random", "banditron", "linucb", "cts", "nb1", "nb2", "nb3"]


# ---------------------------------------------------------------- schedule helpers (must match data.Stream / run.py)
def mode_name(drift_every, shifts=None):
    if not drift_every:
        return "stationary"
    if shifts:
        return f"recur{'-'.join(map(str, shifts))}_e{drift_every}"
    return "drift"


def shift_at(t, every, shifts):
    k = t // every
    return shifts[k % len(shifts)] if shifts else k


def change_points(T, every, shifts):
    return [t for t in range(every, T, every)
            if shift_at(t, every, shifts) % N_ARMS != shift_at(t - 1, every, shifts) % N_ARMS]


def is_revisit(c, every, shifts):
    """True if the mapping that starts at step c was already in force earlier in the run."""
    m = shift_at(c, every, shifts) % N_ARMS
    return any(shift_at(j * every, every, shifts) % N_ARMS == m for j in range(c // every))


def find_runs(out_dir, T, drift_every, shifts):
    """{algo: [paths]} for all algorithms that have logs for this setting."""
    pat = f"_{mode_name(drift_every, shifts)}_T{T}_run"
    runs = {}
    for f in sorted(glob.glob(os.path.join(out_dir, f"*{pat}*.npz"))):
        runs.setdefault(os.path.basename(f).split(pat)[0], []).append(f)
    order = [a for a in ALL_ALGOS if a in runs] + sorted(a for a in runs if a not in ALL_ALGOS)
    return {a: runs[a] for a in order}


# ---------------------------------------------------------------- adaptation
def adaptation_stats(reward, cps, T, window, ratio, pre_window):
    """One dict per change point c (regime = [c, next change point))."""
    cs = np.concatenate([[0], np.cumsum(reward, dtype=np.int64)])
    out = []
    for i, c in enumerate(cps):
        e = cps[i + 1] if i + 1 < len(cps) else T
        pw = min(pre_window, c)
        pre = (cs[c] - cs[c - pw]) / pw
        t = np.arange(c + window, e + 1)                   # end points of the trailing window
        if len(t) == 0:
            continue
        trail = (cs[t] - cs[t - window]) / window
        hit = np.nonzero(trail >= ratio * pre)[0]
        censored = len(hit) == 0
        out.append({"c": c, "tau": (e - c) if censored else int(t[hit[0]] - c), "censored": censored,
                    "min_acc": float(trail.min()), "pre": float(pre),
                    "lost": float(pre * (e - c) - (cs[e] - cs[c]))})
    return out


def med_iqr(v):
    if len(v) == 0:
        return "-"
    q1, m, q3 = np.percentile(v, [25, 50, 75])
    return f"{m:,.0f} [{q1:,.0f}-{q3:,.0f}]"


def adaptation_table(runs, T, every, shifts, window, ratio, pre_window):
    cps = change_points(T, every, shifts)
    print(f"\n=== adaptation after drift: {mode_name(every, shifts)}, T={T:,}, {len(cps)} changes "
          f"(trailing {window:,}-step accuracy >= {ratio:g} x pre-change level) ===")
    print("adapt = steps after the change (median [IQR] over runs x changes); cens = never recovered within the regime")
    print(f"{'algo':<14}{'runs':>4} | {'new: adapt':>24}{'cens':>6} | {'revisit: adapt':>24}{'cens':>6} | "
          f"{'min acc':>8}{'lost (k)':>10}")
    for algo, files in runs.items():
        new, rev, allst = [], [], []
        for f in files:
            for s in adaptation_stats(np.load(f)["reward"], cps, T, window, ratio, pre_window):
                (rev if shifts and is_revisit(s["c"], every, shifts) else new).append(s)
                allst.append(s)
        if not allst:
            continue
        cens = lambda L: f"{100 * np.mean([s['censored'] for s in L]):.0f}%" if L else "-"
        print(f"{algo:<14}{len(files):>4} | {med_iqr([s['tau'] for s in new]):>24}{cens(new):>6} | "
              f"{med_iqr([s['tau'] for s in rev]):>24}{cens(rev):>6} | "
              f"{np.mean([s['min_acc'] for s in allst]):>8.3f}{np.mean([s['lost'] for s in allst]) / 1000:>10,.1f}")


# ---------------------------------------------------------------- detection quality
def detection_stats(events, cps, max_delay):
    """Delay of the first alarm in [c, c + max_delay) per change; every other alarm counts as false."""
    delays, matched = [], 0
    for c in cps:
        hit = [a for a in events if c <= a < c + max_delay]
        if hit:
            delays.append(int(hit[0] - c))
            matched += 1
        else:
            delays.append(None)
    return {"delays": delays, "missed": sum(d is None for d in delays), "false": len(events) - matched}


def detection_table(runs, T, every, shifts, max_delay):
    cps = change_points(T, every, shifts)
    rows = []
    for algo, files in runs.items():
        per = []
        for f in files:
            d = np.load(f)
            if "events" in d.files and len(d["events"]) > 0:
                per.append(detection_stats(d["events"].tolist(), cps, max_delay))
        if per:
            rows.append((algo, len(per), per))
    if not rows:
        return
    print(f"\n=== detector quality (alarm within {max_delay:,} steps of a true change counts as a detection) ===")
    print(f"{'algo':<14}{'runs':>4}  {'delay (median)':>15}{'missed':>9}{'false alarms/run':>18}")
    for algo, n, per in rows:
        delays = [d for p in per for d in p["delays"] if d is not None]
        missed = 100 * np.mean([p["missed"] / len(cps) for p in per])
        print(f"{algo:<14}{n:>4}  {np.median(delays) if delays else float('nan'):>15,.0f}{missed:>8.0f}%"
              f"{np.mean([p['false'] for p in per]):>18.1f}")

def decision_table(runs, T, every, shifts):
    """Recall-or-spawn decisions of memory agents (logged in `decisions`: step, recalled, born step of the entry)."""
    rows = []
    for algo, files in runs.items():
        n = dict(rev=0, rev_ok=0, rev_wrong=0, new=0, new_false=0)
        for f in files:
            d = np.load(f)
            if "decisions" not in d.files:
                continue
            for t, rec, born in d["decisions"].tolist():
                c = ((t - 1) // every) * every
                if c == 0:
                    continue                                       # decision inside the first regime: false alarm
                m_now = shift_at(c, every, shifts) % N_ARMS
                if shifts and is_revisit(c, every, shifts):
                    n["rev"] += 1
                    if rec:
                        ok = shift_at((born // every) * every - 1, every, shifts) % N_ARMS == m_now
                        n["rev_ok" if ok else "rev_wrong"] += 1
                else:
                    n["new"] += 1
                    n["new_false"] += int(rec)
        if n["rev"] + n["new"]:
            rows.append((algo, n))
    if not rows:
        return
    print("\n=== recall decisions (revisit = mapping seen before; a good agent recalls the right entry on revisits "
          "and spawns on new mappings) ===")
    print(f"{'algo':<18}{'revisits':>9}{'right recall':>14}{'wrong recall':>14}{'new regimes':>13}{'false recall':>14}")
    for algo, n in rows:
        print(f"{algo:<18}{n['rev']:>9}{n['rev_ok']:>14}{n['rev_wrong']:>14}{n['new']:>13}{n['new_false']:>14}")

def replay_table(algo, files, T, every, shifts, slacks, thresholds, max_delay, n_runs):
    from nonstationarity.extension import CusumDetector
    cps = change_points(T, every, shifts)
    print(f"\n=== CUSUM replay on saved {algo} logs (loss = 1 - reward), {min(n_runs, len(files))} run(s) ===")
    print(f"{'slack':>6}{'thresh':>8}  {'delay (median)':>15}{'missed':>9}{'false alarms/run':>18}")
    losses = [(1.0 - np.load(f)["reward"].astype(float)).tolist() for f in files[:n_runs]]
    for sl in slacks:
        for h in thresholds:
            per = []
            for loss in losses:
                det = CusumDetector(slack=sl, threshold=h)
                per.append(detection_stats([t for t, l in enumerate(loss) if det.update(l)], cps, max_delay))
            delays = [d for p in per for d in p["delays"] if d is not None]
            print(f"{sl:>6g}{h:>8g}  {np.median(delays) if delays else float('nan'):>15,.0f}"
                  f"{100 * np.mean([p['missed'] / len(cps) for p in per]):>8.0f}%"
                  f"{np.mean([p['false'] for p in per]):>18.1f}")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2_250_000)
    p.add_argument("--drift_every", type=int, default=500_000)
    p.add_argument("--shifts", default="")
    p.add_argument("--results", default="results")
    p.add_argument("--algos", default="all", help="comma list or 'all' (those with logs)")
    p.add_argument("--window", type=int, default=2000, help="trailing window for adaptation time")
    p.add_argument("--ratio", type=float, default=0.9, help="recovered = trailing accuracy >= ratio x pre-change level")
    p.add_argument("--pre_window", type=int, default=20_000, help="steps before a change used for the pre-change level")
    p.add_argument("--max_delay", type=int, default=5_000)
    p.add_argument("--replay", default="", help="ALGO whose saved reward logs the CUSUM detector is replayed on")
    p.add_argument("--slacks", default="0.1,0.2,0.3")
    p.add_argument("--thresholds", default="10,20,40")
    p.add_argument("--replay_runs", type=int, default=3)
    a = p.parse_args()

    shifts = [int(s) for s in a.shifts.split(",")] if a.shifts else None
    runs = find_runs(a.results, a.steps, a.drift_every, shifts)
    if not runs:
        raise SystemExit(f"No logs for T={a.steps}, {mode_name(a.drift_every, shifts)} in {a.results}/")
    if a.algos != "all":
        runs = {k: v for k, v in runs.items() if k in a.algos.split(",")}
    if a.replay:
        replay_table(a.replay, runs[a.replay], a.steps, a.drift_every, shifts,
                     [float(x) for x in a.slacks.split(",")], [float(x) for x in a.thresholds.split(",")],
                     a.max_delay, a.replay_runs)
        return
    adaptation_table(runs, a.steps, a.drift_every, shifts, a.window, a.ratio, a.pre_window)
    detection_table(runs, a.steps, a.drift_every, shifts, a.max_delay)
    decision_table(runs, a.steps, a.drift_every, shifts)


if __name__ == "__main__":
    main()