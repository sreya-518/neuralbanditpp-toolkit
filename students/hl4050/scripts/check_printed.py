"""Release B3 only after all three development seeds finish on both streams."""
import argparse
import json
from pathlib import Path

import numpy as np

from ncb.reproduction import repro_check
from ncb.runner import RESULTS_DIR

PLAIN_CURVES = (Path(__file__).resolve().parents[1] / "docs/search_sources/experiments/"
                "claude_marginal/reference/figure1_comparison_dev_seeds.json")


def check(directory):
    _, specs = repro_check()
    measurements = {}
    drift_tail = {}
    pending = []
    for s in specs:
        path = directory / "checkpoints" / "repro_check" / s.label / f"{s.seed}.npz"
        if not path.exists():
            pending.append(f"{s.label}/{s.seed}")
            continue
        with np.load(path) as z:
            r = z["cum_reward"]
            if r.shape != (500,) or not np.all(np.isfinite(r)) or np.any(np.diff(r, prepend=0) < 0):
                raise ValueError(f"invalid trajectory at {path}")
            measurements.setdefault(s.label, {})[s.seed] = float((r[-1] - r[-21]) / 1000)
            if s.label.startswith("C1/"):
                drift_tail.setdefault(s.label, {})[s.seed] = float((r[-1] - r[-11]) / 500)
    scores = {k:float(np.mean(list(values.values()))) for k,values in measurements.items() if len(values)==3}
    if pending:
        return dict(status="pending", missing=len(pending), completed=18-len(pending), tail_accuracy_pct=scores)
    comparisons = {"C0/NB2-printed (drawn model)":81.4, "C0/NB3-printed":81.0}
    differences = {label:scores[label] - target for label,target in comparisons.items()}
    published = json.loads(PLAIN_CURVES.read_text())
    windows = {label: 100_000 for label in comparisons}
    for name, plain in [("C1/NB2-printed (drawn model)", "NB2"), ("C1/NB3-printed", "NB3")]:
        points = published["ours"][f"drift|{plain}|plain step"]
        times = points["t"][-2:]
        if times != [2_450_000, 2_500_000] or points["n_seeds"] != 3:
            raise ValueError(f"Unexpected archived C1 plain-step reference for {plain}")
        window = times[1] - times[0]
        regret_difference = (points["regret_k"][-1] - points["regret_k"][-2]) * 1000
        comparisons[name] = 100 * (published["reference"] - regret_difference / window)
        differences[name] = float(np.mean(list(drift_tail[name].values())) - comparisons[name])
        windows[name] = window
    passed = all(abs(diff) <= 5.0 for diff in differences.values())
    return dict(status="pass" if passed else "investigate", completed=18, missing=0,
                tail_accuracy_pct=scores, per_seed_pct=measurements, difference_pp=differences,
                comparison_window_rounds=windows, plain_accuracy_pct=comparisons,
                c1_final50k_per_seed_pct=drift_tail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    result = check(args.results)
    if result["status"] != "pending":
        (args.results / "repro_check_gate.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    raise SystemExit({"pass":0,"pending":2,"investigate":1}[result["status"]])
