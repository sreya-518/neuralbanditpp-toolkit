"""Compare runs without drift to runs with drift.

Usage (after `python run_experiments.py --stationary`):
    python stationary_summary.py

For every dataset and condition found in results_stationary/<dataset>/ it prints the mean
rolling reward without drift and with drift (from results/<dataset>/), averaged over seeds
with 95% t-intervals, plus the "drift cost" (no drift minus drift, computed seed by seed,
because a seed gives every run the same data order) and the share of the no-drift reward
that is kept under drift. Random-action and majority-class levels are included for reference.

The reward is averaged over steps WINDOW_START+1 up to the point where the data would start
to repeat (MNIST has 70,000 rows and Shuttle 58,000, so later steps replay the same rows,
which would favor the run without drift).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
WINDOW_START = 20_000   # skip the initial learning phase

# dataset: (number of actions, majority-class share, last step before rows are replayed)
INFO = {
    "covertype": (7, 0.488, 100_000),
    "mnist":     (10, 0.113, 70_000),
    "shuttle":   (7, 0.786, 58_000),
}


def window_reward(csv_path, last_step):
    df = pd.read_csv(csv_path)
    last_step = min(last_step, df["step"].max())
    start = min(WINDOW_START, 0.2 * df["step"].max())   # skip the first 20% (learning phase)
    window = df[(df["step"] > start) & (df["step"] <= last_step)]
    return window["rolling_reward"].mean()


def seed_of(path):
    return int(re.search(r"_seed(\d+)\.csv$", path.name).group(1))


def per_seed(folder, condition, last_step):
    return {seed_of(f): window_reward(f, last_step) for f in sorted(folder.glob(f"{condition}_seed*.csv"))}


def mean_ci(values):
    values = list(values)
    n = len(values)
    if n == 0:
        return np.nan, np.nan, 0
    half = T975.get(n - 1, 1.96) * np.std(values, ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return float(np.mean(values)), half, n


rows = []
for stationary_folder in sorted(Path("results_stationary").glob("*")):
    dataset = stationary_folder.name
    k, majority, last_step = INFO.get(dataset, (None, None, 100_000))
    conditions = sorted({re.sub(r"_seed\d+\.csv$", "", f.name) for f in stationary_folder.glob("*.csv")})
    for condition in conditions:
        still = per_seed(stationary_folder, condition, last_step)
        drift = per_seed(Path("results") / dataset, condition, last_step)
        common = sorted(set(still) & set(drift))
        cost = [still[s] - drift[s] for s in common]          # paired by seed
        kept = [drift[s] / still[s] for s in common]
        m_still, h_still, n_still = mean_ci(still.values())
        m_drift, h_drift, n_drift = mean_ci(drift.values())
        m_cost, h_cost, _ = mean_ci(cost)
        m_kept, _, _ = mean_ci(kept)
        rows.append({
            "dataset": dataset,
            "condition": condition,
            "random": round(1 / k, 3) if k else "",
            "majority": majority if majority else "",
            "no_drift": f"{m_still:.3f} +/- {h_still:.3f} (n={n_still})",
            "with_drift": f"{m_drift:.3f} +/- {h_drift:.3f} (n={n_drift})",
            "drift_cost": f"{m_cost:.3f} +/- {h_cost:.3f}",
            "share_kept": f"{m_kept:.2f}",
        })

if not rows:
    raise SystemExit("No files found in results_stationary/. Run: python run_experiments.py --stationary")

table = pd.DataFrame(rows)
print(f"Mean rolling reward over steps {WINDOW_START:,} to the end of the first pass through the data\n")
print(table.to_string(index=False))
table.to_csv("stationary_vs_drift.csv", index=False)
print("\nSaved stationary_vs_drift.csv")
