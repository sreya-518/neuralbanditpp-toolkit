"""
run.py
Runs bandit algorithms on the Forest Cover stream, logs per-step results, trains the offline comparator
used for regret, and prints a summary table.

Examples
  python run.py --algo nb2 --steps 100000                          # quick check, 1 run
  python run.py --algo all --steps 2250000 --runs 10               # stationary
  python run.py --algo all --steps 2250000 --runs 10 --drift_every 500000          # paper's drift
  python run.py --algo all --steps 2250000 --runs 10 --drift_every 250000 --shifts 0,1,2   # recurring drift
  python run.py --summary_only --steps 2250000 --drift_every 250000 --shifts 0,1,2

Per run, results/{algo}_{mode}_T{steps}_run{seed}.npz stores two uint8 arrays of length T:
  reward[t] : reward earned by the algorithm
  comp[t]   : reward the offline comparator would have earned on the same step
and, for agents that detect changes, `events` (step indices of alarms).
mode = stationary | drift | recur{shifts}_e{period}.
Cumulative regret vs comparator = cumsum(comp - reward);  oracle regret = cumsum(1 - reward).
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algorithms.bandits import ALGOS
from algorithms.baselines import BASELINES
from data.data import get_dataset, Stream, N_ARMS
from nonstationarity.extension import EXT_DEFAULT, is_extension, make_extension

ALL_ALGOS = ["random", "banditron", "linucb", "cts", "nb1", "nb2", "nb3"]
RESULTS_DIR = "results"
COMP_PATH = "data/comparator_preds.pt"
WINDOW = 100_000                                 # accuracy is measured on the last 100,000 predictions


# ---------------------------------------------------------------- offline comparator
def train_comparator(X, y, epochs=20, batch=1024, lr=1e-3, seed=0, verbose=True):
    """MLP classifier on the 94 binary features, trained on 90% of the data, held-out accuracy on 10%.
    Returns (network, held-out accuracy)."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    perm = torch.randperm(len(y), generator=g)
    n_test = len(y) // 10
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    net = nn.Sequential(nn.Linear(X.shape[1], 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(),
                        nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, N_ARMS))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    acc = 0.0
    for ep in range(epochs):
        net.train()
        order = train_idx[torch.randperm(len(train_idx), generator=g)]
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            loss = F.cross_entropy(net(X[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            acc = (net(X[test_idx]).argmax(1) == y[test_idx]).float().mean().item()
        if verbose:
            print(f"  comparator epoch {ep + 1:>2}/{epochs}  held-out accuracy = {acc:.4f}")
    return net, acc


def get_comparator_preds(X, y, path=COMP_PATH, epochs=20):
    """Predicted class of the offline comparator for every sample (cached on disk).
    Returns (preds [N] long, held-out accuracy)."""
    if os.path.exists(path):
        d = torch.load(path)
        if len(d["preds"]) == len(y):
            return d["preds"], d["heldout_acc"]
    print("Training offline comparator (cached afterwards) ...")
    net, acc = train_comparator(X, y, epochs=epochs)
    with torch.no_grad():
        preds = torch.cat([net(X[i:i + 8192]).argmax(1) for i in range(0, len(y), 8192)])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"preds": preds, "heldout_acc": acc}, path)
    return preds, acc


# ---------------------------------------------------------------- running
def make_agent(name, dim, n_arms, seed, change_points=None):
    if is_extension(name):
        return make_extension(name, dim, n_arms, seed, change_points)
    if name in ALGOS:
        return ALGOS[name](dim, n_arms, seed=seed)
    return BASELINES[name](dim, n_arms, seed=seed)


def run_one(name, X, y, comp_correct, T, drift_every, seed, shifts=None, log_every=100_000):
    """One run of one algorithm. comp_correct: uint8 numpy [N], 1 where the comparator is right.
    Under drift the comparator is assumed to track the current label->arm mapping, so its hit
    on a sample does not change with the drift: comp[t] = comp_correct[sample index at t].
    Returns (reward, comp, events); events = alarm steps for agents that expose `.events`."""
    stream = Stream(X, y, drift_every=drift_every or None, seed=seed, shifts=shifts)
    agent = make_agent(name, stream.dim, stream.n_arms, seed, stream.change_points(T))
    reward = np.zeros(T, dtype=np.uint8)
    t0 = time.time()
    for t in range(T):
        x = stream.context(t)
        arm = agent.act(x)
        r = stream.reward(t, arm)
        agent.update(x, arm, r)
        reward[t] = int(r)
        if (t + 1) % log_every == 0:
            print(f"    {name} seed={seed} t={t + 1:>9,}  acc(last {log_every:,}) = "
                  f"{reward[t + 1 - log_every:t + 1].mean():.3f}  [{time.time() - t0:.0f}s]")
    idx = (stream.start + np.arange(T)) % stream.N
    events = np.array(getattr(agent, "events", []), dtype=np.int64)
    decisions = np.array(getattr(agent, "decisions", []), dtype=np.int64).reshape(-1, 3)
    return reward, comp_correct[idx], events, decisions


def mode_name(drift_every, shifts=None):
    if not drift_every:
        return "stationary"
    if shifts:
        return f"recur{'-'.join(map(str, shifts))}_e{drift_every}"
    return "drift"


def result_path(out_dir, name, T, drift_every, seed, shifts=None):
    return os.path.join(out_dir, f"{name}_{mode_name(drift_every, shifts)}_T{T}_run{seed}.npz")


# ---------------------------------------------------------------- summary
def metrics(reward, comp):
    w = min(WINDOW, len(reward))
    return {
        "acc": reward[-w:].mean(),
        "regret_comp": float((comp.astype(np.int64) - reward).sum()),
        "regret_oracle": float(len(reward) - reward.sum()),
    }


def summarize(algos, T, drift_every, out_dir=RESULTS_DIR, shifts=None):
    """Table over all saved runs (mean +- std)."""
    w = min(WINDOW, T)
    print(f"\n=== {mode_name(drift_every, shifts)}, T={T:,}, accuracy on last {w:,} steps ===")
    print(f"{'algo':<14}{'runs':>5}  {'accuracy':>14}  {'cum. regret vs comp.':>21}  {'oracle regret':>14}")
    for a in algos:
        files = sorted(glob.glob(result_path(out_dir, a, T, drift_every, "*", shifts)))
        if not files:
            continue
        ms = []
        for f in files:
            d = np.load(f)
            ms.append(metrics(d["reward"], d["comp"]))
        acc = np.array([m["acc"] for m in ms])
        rc = np.array([m["regret_comp"] for m in ms])
        ro = np.array([m["regret_oracle"] for m in ms])
        print(f"{a:<14}{len(ms):>5}  {acc.mean():>8.3f}+-{acc.std():.3f}  "
              f"{rc.mean():>21,.0f}  {ro.mean():>14,.0f}")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default=None, help="comma list or 'all': " + ",".join(ALL_ALGOS))
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--drift_every", type=int, default=0, help="0 = stationary; e.g. 500000 for the class-swap drift")
    p.add_argument("--shifts", default="", help="recurring drift: comma list of rotations cycled every "
                   "--drift_every steps, e.g. 0,1,2")
    p.add_argument("--seed", type=int, default=0, help="first run seed; run i uses seed+i")
    p.add_argument("--out", default=RESULTS_DIR)
    p.add_argument("--comp_epochs", type=int, default=20)
    p.add_argument("--overwrite", action="store_true", help="re-run even if a result file exists")
    p.add_argument("--summary_only", action="store_true")
    a = p.parse_args()

    shifts = [int(s) for s in a.shifts.split(",")] if a.shifts else None
    if shifts and not a.drift_every:
        p.error("--shifts needs --drift_every (the period of each shift)")
    algo = a.algo or ("all" if a.summary_only else "nb1")
    algos = ALL_ALGOS + EXT_DEFAULT if algo == "all" else EXT_DEFAULT if algo == "ext" else algo.split(",")
    if not a.summary_only:
        X, y = get_dataset()
        preds, acc = get_comparator_preds(X, y, epochs=a.comp_epochs)
        comp_correct = (preds == y).numpy().astype(np.uint8)
        print(f"Comparator: held-out accuracy {acc:.4f}, accuracy on whole stream data "
              f"{comp_correct.mean():.4f}")
        os.makedirs(a.out, exist_ok=True)
        for name in algos:
            for i in range(a.runs):
                seed = a.seed + i
                path = result_path(a.out, name, a.steps, a.drift_every, seed, shifts)
                if os.path.exists(path) and not a.overwrite:
                    print(f"  skip {path} (exists)")
                    continue
                print(f"  {name}  run {i + 1}/{a.runs}  seed={seed}")
                reward, comp, events, decisions = run_one(name, X, y, comp_correct, a.steps, a.drift_every, seed, shifts)
                np.savez_compressed(path, reward=reward, comp=comp, events=events, seed=seed,
                                    steps=a.steps, drift_every=a.drift_every, decisions=decisions,
                                    shifts=np.array(shifts or [], dtype=np.int64))
    summarize(algos, a.steps, a.drift_every, a.out, shifts)


if __name__ == "__main__":
    main()