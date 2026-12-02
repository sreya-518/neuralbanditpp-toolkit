"""Reproduce the results of NeuralBandit++ (Yizhi Wang, yw4680) with one command.

    python reproduce.py              # main result: RouterBench, lambda = 0.1 (Table 2 of the paper)
    python reproduce.py --all        # every experiment in the paper, Forest Cover included
    python reproduce.py --workers 8  # number of parallel processes (default: all cores but one)

Steps: download the two public datasets, embed the RouterBench prompts, run the
experiments (finished runs are skipped, so an interrupted command can simply be
run again), rebuild the tables (paper/tables), figures (figures/) and
results/summary.json, and print the reproduced numbers next to the reported ones.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SUMMARY = os.path.join(ROOT, "results", "summary.json")
MAIN_ROWS = ["NB1", "NB2", "NB3", "NB++", "LinUCB", "LinTS", "NeuralTS", "kNN router",
             "Always GPT-4", "Random"]


def step(title, *args):
    print(f"\n=== {title} ===", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    print(f"--- {title}: done in {time.time() - t0:.0f}s", flush=True)


def load_summary():
    if not os.path.exists(SUMMARY):
        return {}
    with open(SUMMARY) as f:
        return json.load(f)


def compare(reported, reproduced):
    rep, new = reported.get("routing_main", {}), reproduced.get("routing_main", {})
    print("\nRouterBench, lambda = 0.1: mean utility over 10 seeds (95% CI)")
    print(f"{'router':14s} {'reproduced':>16s} {'reported':>10s}")
    for name in MAIN_ROWS:
        if name not in new:
            continue
        m, c = new[name]["util"]
        old = f"{rep[name]['util'][0]:.3f}" if name in rep else "-"
        print(f"{name:14s} {m:10.3f} ± {c:.3f} {old:>10s}")
    if "NB++" in new and "NB3" in new:
        gain = new["NB++"]["util"][0] - new["NB3"]["util"][0]
        print(f"\nNeuralBandit++ - NeuralBandit3: {gain:+.3f} utility")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true",
                    help="run every experiment in the paper (about 63 CPU-hours; ~6 h on 20 threads)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    w = str(args.workers)
    reported = load_summary()

    step("Download Forest Cover and RouterBench", "scripts/download_data.py")
    if not os.path.exists(os.path.join(ROOT, "data", "routerbench_processed.npz")):
        step("Embed the RouterBench prompts (MiniLM)", "scripts/prepare_routerbench.py")
    if not os.path.exists(os.path.join(ROOT, "results", "routing", "tuning.json")):
        step("Tune the routing baselines on the offline split",
             "scripts/run_routing.py", "--exp", "tune", "--workers", w)
    step("RouterBench, stationary stream (Table 2)",
         "scripts/run_routing.py", "--exp", "main", "--workers", w)
    if args.all:
        for exp in ("drift", "ablation", "pareto"):
            step(f"RouterBench, {exp} experiments", "scripts/run_routing.py", "--exp", exp, "--workers", w)
        step("Forest Cover Type: reproduction, NeuralBandit++ and ablations",
             "scripts/run_covertype.py", "--workers", w)
    step("Tables, figures and results/summary.json", "scripts/analyze.py")
    compare(reported, load_summary())


if __name__ == "__main__":
    main()
