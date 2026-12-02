"""
stats.py
Paired comparison of cumulative regret between agents, seed by seed (same seed = same stream, so differences are paired).

  python stats.py --kind forest --steps 2250000 --drift_every 250000 --shifts 0,1,2 --base nb2 --algos nb2_cpm,nb2_cpm_F1,nb2_reset
  python stats.py --kind forest --steps 2250000 --drift_every 500000 --base nb2 --algos nb2_cpm       # paper drift
  python stats.py --kind game   --steps 300000  --drift_every 25000  --base nb2 --algos nb2_cpm_F1,nb2_reset,nb2_cpm_opp_F1
  python stats.py --kind game   --steps 300000  --drift_every 25000  --base nb2_cpm --algos nb2_cpm_F1    # fresh vs keep

saving = regret(base) - regret(agent): positive means the agent beats the base. Regret is vs the offline comparator
(forest) or the pseudo-regret against the best arm (game). t = mean / standard error; 'sig' means |t| exceeds the
two-sided 5% critical value of the t distribution with n-1 degrees of freedom.
"""
import argparse
import os

import numpy as np

from evaluation.analysis import mode_name

T_CRIT = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}   # two-sided 5%, by df


def regret_of(path, kind):
    d = np.load(path)
    if kind == "game":
        return float(d["regret"].astype(np.float64).sum())
    return float((d["comp"].astype(np.int64) - d["reward"]).sum())


def path_of(a, algo, seed):
    if a.kind == "game":
        return os.path.join(a.results, f"{algo}_game-{a.dwell}_e{a.drift_every}_T{a.steps}_run{seed}.npz")
    shifts = [int(s) for s in a.shifts.split(",")] if a.shifts else None
    return os.path.join(a.results, f"{algo}_{mode_name(a.drift_every, shifts)}_T{a.steps}_run{seed}.npz")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["forest", "game"], required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--drift_every", type=int, required=True)
    p.add_argument("--shifts", default="")
    p.add_argument("--dwell", default="fixed")
    p.add_argument("--base", default="nb2")
    p.add_argument("--algos", required=True)
    p.add_argument("--results", default=None, help="default: results (forest) / results_game (game)")
    p.add_argument("--max_seed", type=int, default=50)
    a = p.parse_args()
    a.results = a.results or ("results_game" if a.kind == "game" else "results")

    seeds_of = lambda algo: {s for s in range(a.max_seed) if os.path.exists(path_of(a, algo, s))}
    base_seeds = seeds_of(a.base)
    if not base_seeds:
        raise SystemExit(f"No logs for base agent {a.base!r} in {a.results}/")
    print(f"\npaired regret savings vs {a.base} ({a.kind}, T={a.steps:,}); saving = regret({a.base}) - regret(agent)")
    print(f"{'agent':<18}{'seeds':>6}{'mean saving':>14}{'rel.':>8}{'std err':>10}{'t':>7}{'wins':>8}  sig(5%)")
    for algo in a.algos.split(","):
        seeds = sorted(base_seeds & seeds_of(algo))
        if len(seeds) < 2:
            print(f"{algo:<18}{len(seeds):>6}   (need at least 2 common seeds)")
            continue
        rb = np.array([regret_of(path_of(a, a.base, s), a.kind) for s in seeds])
        ra = np.array([regret_of(path_of(a, algo, s), a.kind) for s in seeds])
        d = rb - ra
        se = d.std(ddof=1) / np.sqrt(len(d))
        t = d.mean() / se if se > 0 else float("inf") * np.sign(d.mean())
        crit = T_CRIT.get(len(d) - 1, 2.2)
        print(f"{algo:<18}{len(seeds):>6}{d.mean():>14,.0f}{100 * d.mean() / rb.mean():>7.1f}%{se:>10,.0f}{t:>7.1f}"
              f"{int((d > 0).sum()):>5}/{len(d):<2}  {'yes' if abs(t) > crit else 'no'}")


if __name__ == "__main__":
    main()