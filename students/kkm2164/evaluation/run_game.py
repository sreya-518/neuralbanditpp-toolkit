"""
run_game.py
Runs the agents on the regime-switching game (envs.py), logs every step and prints the summary tables.

  python run_game.py --algo all --steps 300000 --drift_every 25000 --runs 10          # recurring regimes 0,1,2,0,1,2,...
  python run_game.py --algo nb2,nb2_cpm --steps 60000 --drift_every 10000             # quick check
  python run_game.py --algo all --steps 300000 --drift_every 25000 --dwell random     # irregular dwell times
  python run_game.py --summary_only --steps 300000 --drift_every 25000

Per run, results_game/{algo}_game-{dwell}_e{every}_T{steps}_run{seed}.npz stores
  reward[t]   : reward earned (0/1)
  regret[t]   : pseudo-regret, expected payoff of the best arm minus that of the played arm
  optimal[t]  : 1 if the played arm was the best arm
  events, decisions : alarm steps and recall/spawn decisions (agents with change detection)
  regimes[t], cps : the opponent's regime at every step and the true change points
Agents: ["nb2", "nb2_reset", "nb2_oracle_reset", "nb2_oracle_cpm", "nb2_oracle_cpm_F1",
                "nb2_cpm", "nb2_cpm_opp", "nb2_cpm_both",                                   # keep adapting model on a spawn
                "nb2_cpm_F1", "nb2_cpm_opp_F1", "nb2_cpm_rm_F1", "nb2_cpm_nn_F1", "nb2_cpm_rmnn_F1"]   # fresh spawn, by signal   (+ options, e.g. nb2_cpm_S2_w50; _F1 = spawn a FRESH model
        when no stored one matches)
"""
import argparse
import glob
import os
import time

import numpy as np

from evaluation.analysis import adaptation_stats, detection_stats, med_iqr
from nonstationarity.envs import GameStream
from evaluation.run import make_agent

GAME_DEFAULT = ["nb2", "nb2_reset", "nb2_oracle_reset", "nb2_oracle_cpm", "nb2_oracle_cpm_F1",
                "nb2_cpm", "nb2_cpm_opp", "nb2_cpm_both",                                   # keep adapting model on a spawn
                "nb2_cpm_F1", "nb2_cpm_opp_F1", "nb2_cpm_rm_F1", "nb2_cpm_nn_F1", "nb2_cpm_rmnn_F1"]   # fresh spawn, by signal
RESULTS_DIR = "results_game"


def game_path(out_dir, name, T, every, dwell, seed):
    return os.path.join(out_dir, f"{name}_game-{dwell}_e{every}_T{T}_run{seed}.npz")


# ---------------------------------------------------------------- running
def run_game_one(name, T, every, dwell, seed, K=4, log_every=100_000):
    game = GameStream(T, K, drift_every=every, dwell=dwell, seed=seed)
    agent = make_agent(name, game.dim, game.n_arms, seed, game.change_points())
    reward, regret, optimal = np.zeros(T, np.uint8), np.zeros(T, np.float32), np.zeros(T, np.uint8)
    t0 = time.time()
    for t in range(T):
        x = game.context(t)
        arm = agent.act(x)
        r = game.reward(t, arm)
        if hasattr(agent, "observe"):
            agent.observe(game.opponent_action(t))          # the opponent's action is revealed after the round
        agent.update(x, arm, r)
        reward[t], regret[t], optimal[t] = int(r), game.regret(t, arm), int(arm == game.best_arm(t))
        if (t + 1) % log_every == 0:
            print(f"    {name} seed={seed} t={t + 1:>9,}  optimal rate (last {log_every:,}) = "
                  f"{optimal[t + 1 - log_every:t + 1].mean():.3f}  [{time.time() - t0:.0f}s]")
    return dict(reward=reward, regret=regret, optimal=optimal,
                events=np.array(getattr(agent, "events", []), dtype=np.int64),
                decisions=np.array(getattr(agent, "decisions", []), dtype=np.int64).reshape(-1, 3),
                regimes=game.regime_at, cps=np.array(game.change_points(), dtype=np.int64))


# ---------------------------------------------------------------- summary
def revisit_flags(regimes, cps):
    """For each change point: has the regime that starts there been seen earlier in the run?"""
    return [int(regimes[c]) in set(np.unique(regimes[:c]).tolist()) for c in cps]


def summarize(algos, T, every, dwell, out_dir, window=500, ratio=0.9, max_delay=2000):
    runs = {a: sorted(glob.glob(game_path(out_dir, a, T, every, dwell, "*"))) for a in algos}
    runs = {a: f for a, f in runs.items() if f}
    if not runs:
        raise SystemExit(f"No logs in {out_dir}/ for game-{dwell}, e={every}, T={T}")

    print(f"\n=== game ({dwell} dwell, regime change every ~{every:,}), T={T:,} ===")
    print(f"{'algo':<18}{'runs':>5}{'reward':>9}{'optimal':>9}  {'cum. pseudo-regret':>22}")
    for a, files in runs.items():
        d = [np.load(f) for f in files]
        reg = np.array([x["regret"].sum() for x in d])
        print(f"{a:<18}{len(files):>5}{np.mean([x['reward'].mean() for x in d]):>9.3f}"
              f"{np.mean([x['optimal'].mean() for x in d]):>9.3f}  {reg.mean():>12,.0f} +-{reg.std():>7,.0f}")

    print(f"\n=== adaptation (trailing {window}-step optimal-arm rate >= {ratio:g} x its pre-change level) ===")
    print("adapt = steps after the change (median [IQR] over runs x changes); regret/change = pseudo-regret within the regime")
    print(f"{'algo':<18}{'new: adapt':>22}{'cens':>6}{'revisit: adapt':>22}{'cens':>6}{'regret/chg new':>16}{'revisit':>9}")
    for a, files in runs.items():
        st = {False: [], True: []}
        for f in files:
            d = np.load(f)
            cps, ends = d["cps"].tolist(), d["cps"].tolist()[1:] + [T]
            rev = revisit_flags(d["regimes"], cps)
            for s, r_, c, e in zip(adaptation_stats(d["optimal"], cps, T, window, ratio, min(5000, cps[0])), rev, cps, ends):
                s["regret"] = float(d["regret"][c:e].sum())
                st[r_].append(s)
        cens = lambda L: f"{100 * np.mean([s['censored'] for s in L]):.0f}%" if L else "-"
        mean_reg = lambda L: f"{np.mean([s['regret'] for s in L]):,.0f}" if L else "-"
        print(f"{a:<18}{med_iqr([s['tau'] for s in st[False]]):>22}{cens(st[False]):>6}"
              f"{med_iqr([s['tau'] for s in st[True]]):>22}{cens(st[True]):>6}"
              f"{mean_reg(st[False]):>16}{mean_reg(st[True]):>9}")

    rows = []
    for a, files in runs.items():
        per = [detection_stats(np.load(f)["events"].tolist(), np.load(f)["cps"].tolist(), max_delay)
               for f in files if len(np.load(f)["events"])]
        if per:
            rows.append((a, per))
    if rows:
        print(f"\n=== detector quality (alarm within {max_delay:,} steps of a true change counts as a detection) ===")
        print(f"{'algo':<18}{'runs':>5}{'delay (median)':>16}{'missed':>9}{'false alarms/run':>18}")
        for a, per in rows:
            delays = [x for p in per for x in p["delays"] if x is not None]
            miss = 100 * np.mean([p["missed"] / max(1, len(p["delays"])) for p in per])
            print(f"{a:<18}{len(per):>5}{np.median(delays) if delays else float('nan'):>16,.0f}{miss:>8.0f}%"
                  f"{np.mean([p['false'] for p in per]):>18.1f}")

    rows = []
    for a, files in runs.items():
        n = dict(rev=0, ok=0, wrong=0, new=0, false=0)
        for f in files:
            d = np.load(f)
            cps, regimes = d["cps"], d["regimes"]
            for t, rec, born in d["decisions"].tolist():
                c = cps[cps <= t - 1]
                if not len(c):
                    continue
                now = int(regimes[t - 1])                         # regime in force when the decision was made
                seen = now in set(np.unique(regimes[:c[-1]]).tolist())
                if seen:
                    n["rev"] += 1
                    if rec:
                        b = cps[cps <= born]
                        ok = len(b) > 0 and int(regimes[b[-1] - 1]) == now      # the entry holds the regime before its change
                        n["ok" if ok else "wrong"] += 1
                else:
                    n["new"] += 1
                    n["false"] += int(rec)
        if n["rev"] + n["new"]:
            rows.append((a, n))
    if rows:
        print("\n=== recall decisions (a good agent recalls the right entry on revisits, spawns on new regimes) ===")
        print(f"{'algo':<18}{'revisits':>9}{'right recall':>14}{'wrong recall':>14}{'new regimes':>13}{'false recall':>14}")
        for a, n in rows:
            print(f"{a:<18}{n['rev']:>9}{n['ok']:>14}{n['wrong']:>14}{n['new']:>13}{n['false']:>14}")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default=None, help="comma list or 'all': " + ",".join(GAME_DEFAULT))
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--drift_every", type=int, default=25_000, help="regime period (mean dwell time if --dwell random)")
    p.add_argument("--dwell", default="fixed", choices=["fixed", "random"])
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--seed", type=int, default=0, help="first run seed; run i uses seed+i")
    p.add_argument("--out", default=RESULTS_DIR)
    p.add_argument("--window", type=int, default=500)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--summary_only", action="store_true")
    a = p.parse_args()

    algo = a.algo or ("all" if a.summary_only else "nb2_cpm")
    algos = GAME_DEFAULT if algo == "all" else algo.split(",")
    if not a.summary_only:
        os.makedirs(a.out, exist_ok=True)
        for name in algos:
            for i in range(a.runs):
                seed = a.seed + i
                path = game_path(a.out, name, a.steps, a.drift_every, a.dwell, seed)
                if os.path.exists(path) and not a.overwrite:
                    print(f"  skip {path} (exists)")
                    continue
                print(f"  {name}  run {i + 1}/{a.runs}  seed={seed}")
                np.savez_compressed(path, **run_game_one(name, a.steps, a.drift_every, a.dwell, seed))
    summarize(algos, a.steps, a.drift_every, a.dwell, a.out, a.window)


if __name__ == "__main__":
    main()