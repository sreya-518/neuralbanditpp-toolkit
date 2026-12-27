"""Run NeuralBandit experiments for several datasets and seeds, in parallel.

Usage (from the folder containing neuralbandit3_improvingactivation.py and datasets.py):
    python run_experiments.py                    # the 14 NeuralBandit conditions, all datasets
    python run_experiments.py mnist shuttle      # only these datasets
    python run_experiments.py --stationary       # control runs WITHOUT concept drift
    python run_experiments.py --baselines        # random, majority-class, windowed and LinUCB baselines
    python run_experiments.py --forgetting       # NeuralBandit with forgetting (experimental)

Options: --steps N, --drift-every N, --seeds 123,124,..., --conditions name1,name2,...

Each run writes results/<dataset>/<condition>_seed<seed>.csv (control runs without drift
are written to results_stationary/<dataset>/ instead). Finished runs are skipped,
so you can stop and restart the script safely.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT = "neuralbandit3_improvingactivation.py"
STEPS = 100_000
DRIFT_EVERY = 5_000
SEEDS = [123, 124, 125, 126, 127]
MODELS = "small"
WORKERS = max(1, (os.cpu_count() or 2) // 2)
OUT = Path("results")

# (condition name, activation, gamma, gamma_model)
FULL_CONDITIONS = [
    ("sigmoid_default", "sigmoid",    0.005, 0.10),
    ("relu",            "relu",       0.005, 0.10),
    ("tanh",            "tanh",       0.005, 0.10),
    ("leaky_relu",      "leaky_relu", 0.005, 0.10),
    ("gamma_0.01",      "sigmoid",    0.01,  0.10),
    ("gamma_0.05",      "sigmoid",    0.05,  0.10),
    ("gamma_0.10",      "sigmoid",    0.10,  0.10),
    ("gm_0.01",         "sigmoid",    0.005, 0.01),
    ("gm_0.05",         "sigmoid",    0.005, 0.05),
    ("gm_0.20",         "sigmoid",    0.005, 0.20),
    ("gm_0.30",         "sigmoid",    0.005, 0.30),
    ("relu_gm_0.01",    "relu",       0.005, 0.01),
    ("tanh_gm_0.01",    "tanh",       0.005, 0.01),
    ("leaky_gm_0.01",   "leaky_relu", 0.005, 0.01),
]

# Forgetting mechanisms, added to the best variant found so far (tanh, gamma_model = 0.01).
# The reference without forgetting is the existing condition "tanh_gm_0.01" (same seeds).
# (condition name, extra command-line arguments)
FORGETTING_CONDITIONS = [
    # EXP3-side forgetting only: every 1,000 steps the selector weights move halfway back to 1
    ("fg_exp3_0.50",     ["--exp3-forgetting", "0.5", "--exp3-forget-every", "1000"]),
    # network-side forgetting only: every 1,000 steps each action's networks are rebuilt from
    # the interactions of the last 2,000 (or 5,000) steps
    ("fg_net_2000",      ["--network-window", "2000", "--network-retrain-every", "1000"]),
    ("fg_net_5000",      ["--network-window", "5000", "--network-retrain-every", "1000"]),
    # soft reset: keep half of the old weights when rebuilding
    ("fg_net_2000_soft", ["--network-window", "2000", "--network-retrain-every", "1000",
                          "--network-blend", "0.5"]),
    # both mechanisms
    ("fg_both_2000",     ["--network-window", "2000", "--network-retrain-every", "1000",
                          "--exp3-forgetting", "0.5", "--exp3-forget-every", "1000"]),
]
FORGETTING_BASE = ("tanh", 0.005, 0.01)   # activation, gamma, gamma_model

# Control runs without drift: a few key conditions are enough to show how well the model
# can learn each dataset when nothing changes.
STATIONARY_CONDITIONS = [c for c in FULL_CONDITIONS
                         if c[0] in ("sigmoid_default", "relu", "tanh", "leaky_relu", "tanh_gm_0.01")]

# Baselines (run by baselines.py): (condition name, algorithm)
BASELINES = [
    ("baseline_random",        "random"),
    ("baseline_majority",      "majority_oracle"),
    ("baseline_windowed",      "windowed_greedy"),
    ("baseline_linucb",        "linucb"),
    ("baseline_linucb_window", "linucb_window"),
]

DATASETS = ["covertype", "mnist", "shuttle"]
# Datasets with fewer rows than STEPS replay their rows; --reshuffle was not used in the reported runs.
RESHUFFLE = set()


def run_one(job):
    """job = (dataset, name, activation, gamma, gamma_model, extra_args, seed)"""
    dataset, name, activation, gamma, gamma_model, extra_args, seed = job
    folder = OUT / dataset
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{name}_seed{seed}.csv"
    if output.exists():
        return f"skip  {dataset}/{output.name}"
    tmp = output.with_suffix(".partial")
    cmd = [
        sys.executable, SCRIPT,
        "--dataset", dataset,
        "--steps", str(STEPS),
        "--drift-every", str(DRIFT_EVERY),
        "--models", MODELS,
        "--activation", activation,
        "--gamma", str(gamma),
        "--gamma-model", str(gamma_model),
        "--seed", str(seed),
        "--output", str(tmp),
    ] + list(extra_args)
    if dataset in RESHUFFLE:
        cmd.append("--reshuffle")
    # One CPU thread per run so parallel runs do not fight each other.
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        return f"FAIL  {dataset}/{output.name}\n{result.stderr[-500:]}"
    tmp.rename(output)  # only finished runs get the final name
    return f"done  {dataset}/{output.name}"


def run_baseline(job):
    dataset, name, algo, seed = job
    folder = OUT / dataset
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{name}_seed{seed}.csv"
    if output.exists():
        return f"skip  {dataset}/{output.name}"
    tmp = output.with_suffix(".partial")
    cmd = [
        sys.executable, "baselines.py",
        "--dataset", dataset,
        "--algo", algo,
        "--steps", str(STEPS),
        "--drift-every", str(DRIFT_EVERY),
        "--seed", str(seed),
        "--output", str(tmp),
    ]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        return f"FAIL  {dataset}/{output.name}\n{result.stderr[-500:]}"
    tmp.rename(output)
    return f"done  {dataset}/{output.name}"


def execute(function, jobs, note=""):
    print(f"{len(jobs)} runs, {WORKERS} in parallel{note}")
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for message in pool.map(function, jobs):
            print(message, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the NeuralBandit experiments")
    parser.add_argument("datasets", nargs="*", help="datasets to run (default: covertype mnist shuttle)")
    parser.add_argument("--stationary", action="store_true", help="control runs without drift")
    parser.add_argument("--baselines", action="store_true", help="run the baselines instead")
    parser.add_argument("--forgetting", action="store_true", help="run the forgetting variants instead")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--drift-every", type=int, default=DRIFT_EVERY)
    parser.add_argument("--seeds", default=",".join(str(x) for x in SEEDS), help="comma-separated seeds")
    parser.add_argument("--conditions", default="", help="comma-separated condition names to keep (default: all)")
    opts = parser.parse_args()

    STEPS, DRIFT_EVERY = opts.steps, opts.drift_every   # run_one / run_baseline read these module-level settings
    SEEDS = [int(x) for x in opts.seeds.split(",")]
    wanted = opts.datasets or DATASETS
    keep = set(c for c in opts.conditions.split(",") if c)

    def selected(rows):
        return [r for r in rows if not keep or r[0] in keep]

    if opts.baselines:
        execute(run_baseline, [(d, n, a, s) for d in wanted for (n, a) in BASELINES for s in SEEDS])
    elif opts.forgetting:
        act, gamma, gamma_model = FORGETTING_BASE
        execute(run_one, [(d, n, act, gamma, gamma_model, extra, s)
                          for d in wanted for (n, extra) in selected(FORGETTING_CONDITIONS) for s in SEEDS])
    elif opts.stationary:
        OUT = Path("results_stationary")
        DRIFT_EVERY = 0                     # 0 = no concept drift
        execute(run_one, [(d, n, a, g, gm, [], s)
                          for d in wanted for (n, a, g, gm) in selected(STATIONARY_CONDITIONS) for s in SEEDS],
                " (no drift)")
    else:
        execute(run_one, [(d, n, a, g, gm, [], s)
                          for d in wanted for (n, a, g, gm) in selected(FULL_CONDITIONS) for s in SEEDS])
