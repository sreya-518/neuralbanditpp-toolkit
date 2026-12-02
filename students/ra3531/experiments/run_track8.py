"""Track 8 with simulated tools (one run per call): the agent's own network + 3 frozen tools.

usage: python experiments/run_track8.py SCENARIO CONFIG SEED
  SCENARIO: stat | env (labels rotate every 250k) | tool (the strong tool renames its labels at 300k) | both
Tools and costs: strong random forest (92.0%, 0.05), kNN-5 (75.0%, 0.01), logistic regression (71.9%, 0.004).
Reward = correct - cost of the call. 1M steps over the 200k stream rows (played in a loop).
"""
import sys, itertools
import numpy as np
from common import ROOT, save_run, downsample_cumsum, Timer
from neuralbandit_pp.data import load_stream
from neuralbandit_pp.llm.tool_agent import run_tool_agent

T = 1_000_000
SCEN = {"stat": (0, 10**9), "env": (250_000, 10**9), "tool": (0, 300_000), "both": (250_000, 300_000)}
#        name:            (map_mode, off_prior, ucb, reprobe, agree)
CONFIGS = {"no_map":             (0, 0.0, 0.0, 0, 0),
           "shared_thompson":    (1, 5.0, 0.0, 0, 0),     # the earlier method (one shared map, Thompson sampling)
           "shared_ucb":         (1, 0.0, 0.1, 0, 0),
           "hybrid_ucb":         (3, 0.0, 0.1, 0, 0),     # FINAL without re-probing
           "pertool_ucb_reprobe": (2, 0.0, 0.1, 1, 0),    # FINAL without the shared map
           "FINAL":              (3, 0.0, 0.1, 1, 0),
           "agreement":          (1, 0.0, 0.1, 0, 1)}     # realign by agreement with the own network (negative)
PERM = np.array(list(itertools.permutations(range(7))), np.int64)


def main(scen, config, seed):
    idx, y, D, _ = load_stream("paper")
    bank = np.load(ROOT / "results" / "tool_bank.npz")
    pool = bank["pool"]
    tools = np.stack([bank["strong_rf"], bank["knn5"], bank["logreg"]], 1).astype(np.int64)
    costs = np.array([0.0, 0.05, 0.01, 0.004])
    drift, rename_at = SCEN[scen]
    mm, prior, ucb, reprobe, agree = CONFIGS[config]
    with Timer() as tm:
        net, used, cor, ntrig = run_tool_agent(idx[pool], y[pool], D, tools, costs, T, drift, True, 400, 0.04, 2e-6,
                                               seed, 0.02, 0.005, mm, 0.999, prior, ucb, reprobe, 0,
                                               rename_at, 0, 3, agree, PERM, 150, 0.01, 256)
    events = sorted(set(([drift * k for k in range(1, T // drift)] if drift else []) + ([rename_at] if rename_at < T else [])))
    post = lambda a, b: float(np.mean([net[e + a:e + b].mean() for e in events])) if events else None
    out = dict(scenario=scen, config=config, seed=seed, cum_net=float(net.sum()), tail_acc=float(cor[-100000:].mean()),
               post_0_5k=post(0, 5000), post_5_20k=post(5000, 20000), post_20_50k=post(20000, 50000),
               strong_tool_use=float(np.mean(used == 1)),
               strong_tool_use_after_rename=float(np.mean(used[rename_at:rename_at + 50000] == 1)) if rename_at < T else None,
               triggers=int(ntrig), seconds=tm.seconds)
    save_run("track8", f"{scen}__{config}__{seed}", out, downsample_cumsum(net, 1000))
    print(out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
