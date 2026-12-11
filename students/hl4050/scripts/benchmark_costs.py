"""One warm, isolated 200,000-round C0 measurement per frozen method, seed 10."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"

from ncb import stage1_experiments as stage1
from ncb import stage2_experiments as stage2
from ncb.reproduction import repro_final
from ncb.runner import RunSpec, _committee_args, run_one

HORIZON = 200_000
COST = ROOT / "results/costs"


def catalogue():
    """Retain each method name once. Prefer its C0 run for methods on several streams."""
    defs = [repro_final, stage1.stage1_core, stage1.stage1_singles_c0, stage1.stage1_f7_f9]
    missing = {}
    if stage1.SCALE_FILE.is_file():
        defs.append(stage1.stage1_g)
    else:
        for name in ("NeuralUCB", "NeuralTS"):
            missing[name] = "The exploration scale has no frozen selection."
    specs = {}
    for experiment in defs:
        for spec in experiment(seeds=(10,))[1]:
            name = spec.label.split("/", 1)[1]
            specs.setdefault(name, replace(spec, label=name, seed=10, env="rotation",
                                           drift_period=0, horizon=HORIZON, log_every=5_000))
    from ncb.experiments import single
    extra = {"Replay": single(100, .3, loss=1, replay_steps=1, replay_window=10_000),
             "Oracle memory": ("memory", {"oracle": True, "J": 0}),
             "Restart": ("memory", {"restart": True, "J": 0})}
    if (ROOT / "configs/stage2_discounts.json").is_file():
        for name, rho in stage2.choice("discounts").items():
            extra[name] = stage2.discounted(name, rho)
    else:
        for name in ("Discounted LinUCB", "Random-feature ridge"):
            missing[name] = "The discount has no frozen selection."
    if (ROOT / "configs/stage2_frozen.json").exists() and (ROOT / "docs/PREREGISTRATION_stage2.md").exists():
        for spec in stage2.confirm(seeds=(10,))[1]:
            extra.setdefault(spec.label.split("/", 1)[1], (spec.kind, spec.params))
    else:
        missing["SnapBack and confirmation ablations"] = "Held-out SnapBack simulation requires a passing gate and preregistration."
    for name, (kind, params) in extra.items():
        specs[name] = RunSpec(name, kind, params, horizon=HORIZON, env="C0", seed=10)
    return specs, missing


def record_path(spec):
    config = json.dumps(asdict(spec), sort_keys=True, separators=(",", ":")).encode()
    return COST / (hashlib.sha256(config).hexdigest() + ".json")


def parameter_count(spec, result, arms, dim):
    """Count prediction parameters and voting weights, including frozen projections and snapshots."""
    p = spec.params
    if spec.kind == "memory":
        return int(result["stored_params"][0])
    if spec.kind == "committee":
        p = _committee_args(p)
        n = len(p["hidden"])
        votes = n * (arms if p["select"] in ("ewa_per_arm", "exp3_per_arm") else 1)
        if p["select"] in ("random_member", "uniform_avg"):
            votes = 0
        return arms * (dim + 1) * sum(p["hidden"]) + votes
    if spec.kind == "neural_ucb":
        return arms * (dim + 1) * p["hidden"]
    if spec.kind == "discounted" and p["feature_count"]:
        return (dim + arms) * p["feature_count"]
    if spec.kind in ("linear", "banditron", "discounted"):
        return arms * dim
    raise KeyError(spec.kind)


def host_info():
    cpuinfo = Path("/proc/cpuinfo")
    model = platform.processor() or platform.machine()
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name") and ":" in line:
                model = line.split(":", 1)[1].strip()
                break
    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return dict(cpu_model=model, logical_cpus=cpu_count, platform=platform.platform())


def measure(name):
    from ncb.data import load_covtype_binary
    spec = catalogue()[0][name]
    ds = load_covtype_binary()
    # Initialize the compiled specialization before measuring a fresh, deterministic run.
    run_one(ds, replace(spec, horizon=1, log_every=1))
    baseline = None
    reset = False
    if sys.platform.startswith("linux"):
        with open("/proc/self/status") as f:
            baseline = next(int(line.split()[1]) for line in f if line.startswith("VmRSS:")) * 1024 / 1e6
        try:
            Path("/proc/self/clear_refs").write_text("5")
            reset = True
        except OSError:
            pass
    start = perf_counter()
    result = run_one(ds, spec)
    seconds = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss * (1 if sys.platform == "darwin" else 1024) / 1e6
    parameters = parameter_count(spec, result, ds.n_arms, ds.n_features)
    output = dict(method=name, stream="C0", seed=10, rounds=HORIZON, workers=1, host=host_info(),
                  seconds=seconds, ms_per_round=seconds * 1000 / HORIZON,
                  stored_parameters=parameters, parameter_mb=8 * parameters / 1e6,
                  peak_increment_mb=max(0., rss_mb - baseline) if reset else None,
                  peak_rss_mb=rss_mb, rss_before_mb=baseline, rss_peak_reset=reset,
                  config=asdict(spec), measured_utc=datetime.now(timezone.utc).isoformat(),
                  final_reward=int(result["cum_reward"][-1]))
    path = record_path(spec)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list eligible methods without running them")
    parser.add_argument("--until", help="end time in UTC ISO-8601; preserve all completed measurements")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    specs, unavailable = catalogue()
    if args.list:
        for name in specs:
            print(name)
        for name, reason in unavailable.items():
            print(f"unavailable: {name} ({reason})", file=sys.stderr)
        return
    COST.mkdir(parents=True, exist_ok=True)
    if args.worker:
        measure(args.worker)
        return
    deadline = datetime.fromisoformat(args.until.replace("Z", "+00:00")) if args.until else None
    if deadline is not None and deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    failed = []
    with (COST / "timing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, spec in specs.items():
            path = record_path(spec)
            if path.is_file():
                existing = json.loads(path.read_text())
                if existing["method"] != name or existing["config"] != asdict(spec):
                    raise ValueError(f"Recorded cost does not match {name}")
                continue
            remaining = (deadline - datetime.now(timezone.utc)).total_seconds() if deadline else None
            if remaining is not None and remaining <= 0:
                print("Timing deadline reached.", flush=True)
                return
            print(f"Measuring {name}", flush=True)
            try:
                process = subprocess.run([sys.executable, __file__, "--worker", name],
                                         cwd=ROOT, timeout=remaining)
            except subprocess.TimeoutExpired:
                print(f"Timing deadline interrupted {name}.", flush=True)
                return
            if process.returncode:
                failed.append((name, process.returncode))
        if failed:
            raise SystemExit(f"Failed timings: {failed}")


if __name__ == "__main__":
    main()
