"""Freeze a scale for each diagonal neural baseline, before its held-out runs."""
import argparse
import json
import os
from tempfile import NamedTemporaryFile
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ncb.runner import RESULTS_DIR, load_experiment
from ncb.stage1_experiments import DEV_SEEDS, HORIZON, SCALES, SCALE_FILE


def tuning_rewards(results_dir):
    """Use the aggregate, or an entirely completed set of atomic checkpoints."""
    experiment = "stage1_g_tune"
    if (results_dir / f"{experiment}.npz").exists() and (results_dir / f"{experiment}.json").exists():
        result, meta = load_experiment(experiment, results_dir=results_dir)
        for label, rec in result.items():
            if tuple(rec["seeds"]) != DEV_SEEDS or meta["configs"][label]["horizon"] != HORIZON:
                raise ValueError(f"Incomplete tuning aggregate for {label}")
        return {label: rec["cum_reward"] for label, rec in result.items()}, f"results/{experiment}.npz"
    base = results_dir / "checkpoints" / experiment
    rewards = {}
    for stream in ("C0", "C1"):
        for mode in ("ucb", "ts"):
            for scale in SCALES:
                label = f"{stream}/Neural{mode.upper()} nu={scale:g}"
                entries = []
                for seed in DEV_SEEDS:
                    path = base / label / f"{seed}.npz"
                    with np.load(path) as z:
                        values = z["cum_reward"]
                    if values.shape != (HORIZON // 5000,):
                        raise ValueError(f"Incomplete tuning checkpoint {path}")
                    entries.append(values)
                rewards[label] = np.array(entries)
    return rewards, f"results/checkpoints/{experiment}"


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--cut", action="store_true", help="apply cut 1 in the overnight plan")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    scores = {}
    nu = {}
    if args.cut:
        nu = {"ucb": 0.1, "ts": 0.1}
        source = "Time-budget cut 1"
    else:
        rewards, source = tuning_rewards(args.results)
        for mode in ("ucb", "ts"):
            scores[mode] = {}
            for scale in SCALES:
                regret = 0.0
                for stream in ("C0", "C1"):
                    label = f"{stream}/Neural{mode.upper()} nu={scale:g}"
                    values = rewards[label]
                    if values.shape != (len(DEV_SEEDS), HORIZON // 5000) or not np.isfinite(values).all():
                        raise ValueError(f"Incomplete tuning curves for {label}")
                    regret += float(np.sum(0.93 * HORIZON - values[:, -1]))
                scores[mode][scale] = regret
            nu[mode] = min(SCALES, key=lambda s: (scores[mode][s], s))
    data = {"nu": nu, "criterion": "Sum of final regret over C0, C1 and seeds 0-2; lowest scale breaks ties",
            "source": source, "summed_regrets": scores}
    encoded = json.dumps(data, indent=2) + "\n"
    # Readers must see either no decision or the entire immutable decision.
    with NamedTemporaryFile("w", dir=SCALE_FILE.parent) as staged:
        staged.write(encoded)
        staged.flush()
        try:
            os.link(staged.name, SCALE_FILE)
        except FileExistsError:
            if SCALE_FILE.read_text() != encoded:
                raise ValueError(f"Scale decision already frozen in {SCALE_FILE}")
    print(encoded)


if __name__ == "__main__":
    main()
