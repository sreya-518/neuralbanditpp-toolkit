
from pathlib import Path
import pandas as pd

SCENARIOS = ["none", "task_mix", "regression"]

METRICS = [
    "accuracy",
    "accuracy_before_drift",
    "accuracy_after_drift",
    "accuracy_math",
    "accuracy_coding",
    "accuracy_qa",
    "final_regret",
]

for scenario in SCENARIOS:

    print("\n" + "=" * 70)
    print("SCENARIO:", scenario)
    print("=" * 70)

    old = pd.read_csv(
        Path("results") / scenario / "all_runs.csv"
    )

    new = pd.read_csv(
        Path("results/final_routing")
        / scenario / "all_runs.csv"
    )

    for metric in METRICS:

        if metric not in old.columns or metric not in new.columns:
            print(f"\nMetric unavailable: {metric}")
            continue

        comparison = pd.concat(
            [
                old.groupby("router")[metric].mean().rename("Original"),
                new.groupby("router")[metric].mean().rename("Final"),
            ],
            axis=1,
        )

        if metric.startswith("accuracy"):
            comparison *= 100

        comparison["Difference"] = (
            comparison["Final"] - comparison["Original"]
        )

        print(f"\n{metric}")
        print(comparison.round(4).to_string())
