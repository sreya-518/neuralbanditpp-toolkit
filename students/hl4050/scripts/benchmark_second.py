"""Measure the second SnapBack designs on C0 after the scientific runs finish."""
import argparse
from dataclasses import asdict, replace
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

from benchmark_costs import HORIZON, ROOT, host_info, parameter_count
from ncb.data import load_covtype_binary
from ncb.runner import RunSpec, run_one

OUT = ROOT / "results" / "followup_costs"


def designs():
    from ncb.stage2_second_experiments import params
    # P1 is an isolated cost benchmark. Its trajectories never enter S3/S4.
    definitions = {f"V{i}": params(i) for i in range(1, 4)}
    gate = ROOT / "logs/snapback_tuning_second.csv"
    rows = []
    if gate.is_file():
        with gate.open() as f:
            rows = list(csv.DictReader(f))
    if len(rows) == 4:
        definitions["V1-P5000"] = params(4)
    passed = next((i for i, r in enumerate(rows, 1)
                   if all(r[k].lower() in ("true", "1") for k in ("H1_pass", "H2_pass"))), None)
    if passed:
        definitions["No recall"] = dict(params(passed), recall=False)
        # The votes-always comparison did not have a timing in last night's archive.
        from ncb.stage2_experiments import gate_params
        definitions["Configuration 5"] = gate_params(5)
    return definitions


def measure(name, parameters):
    spec = RunSpec(name, "memory", parameters, horizon=HORIZON, env="C0", seed=10)
    ds = load_covtype_binary()
    run_one(ds, replace(spec, horizon=1, log_every=1))
    with Path("/proc/self/status").open() as f:
        rss_before = next(int(line.split()[1]) for line in f if line.startswith("VmRSS:")) * 1024 / 1e6
    reset = False
    try:
        Path("/proc/self/clear_refs").write_text("5")
        reset = True
    except OSError:
        pass
    started = perf_counter()
    result = run_one(ds, spec)
    elapsed = perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e6
    count = parameter_count(spec, result, ds.n_arms, ds.n_features)
    record = dict(method=name, stream="C0", seed=10, rounds=HORIZON, workers=1,
                  seconds=elapsed, ms_per_round=1000*elapsed/HORIZON, stored_parameters=count,
                  parameter_mb=8*count/1e6, peak_rss_mb=peak, rss_before_mb=rss_before,
                  peak_increment_mb=max(0., peak-rss_before) if reset else None, rss_peak_reset=reset,
                  host=host_info(), config=asdict(spec), measured_utc=datetime.now(timezone.utc).isoformat())
    target = OUT / (name + ".json")
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    settings = designs()
    if args.worker:
        measure(args.worker, settings[args.worker])
    else:
        for name, configuration in settings.items():
            path = OUT / (name + ".json")
            if path.is_file():
                stored = json.loads(path.read_text())
                assert stored["config"]["params"] == configuration and stored["rounds"] == HORIZON
                continue
            print("Timing", name, flush=True)
            subprocess.run([sys.executable, __file__, "--worker", name], check=True)
