
from pathlib import Path
import pandas as pd

ROOT = Path("results/final_routing")
OUTPUT = Path("results/paper")
OUTPUT.mkdir(parents=True, exist_ok=True)

SCENARIOS = {
    "none": "No drift",
    "task_mix": "Task mix",
    "regression": "Regression",
}

POLICIES = {
    "nb1": "NB1",
    "nb2": "NB2",
    "nb3": "NB3",
    "nb1_moderate": "NB1 (moderate)",
    "nb1_high": "NB1 (high)",
    "da_nb": "DA-NB",
    "rg_nb": "RG-NB",
    "rg_da_nb": "RG-DA-NB",
    "linucb": "LinUCB",
    "router": "Baseline LLM",
    "random": "Random",
    "best single model": "Best single",
    "oracle": "Oracle",
}

tables = {}
regret_tables = {}

for scenario, label in SCENARIOS.items():
    df = pd.read_csv(ROOT / scenario / "all_runs.csv")

    assert set(df["router"]) == set(POLICIES), (
        f"Unexpected policy names: {df['router'].unique()}"
    )

    assert not df.duplicated(["router", "seed"]).any()
    assert df.groupby("router")["seed"].nunique().eq(5).all()

    grouped = df.groupby("router")

    mean = grouped["accuracy"].mean() * 100
    std = grouped["accuracy"].std() * 100

    tables[label] = (
        mean.map("{:.2f}".format)
        + " ± "
        + std.map("{:.2f}".format)
    )

    regret_tables[label] = (
        grouped["final_regret"].mean().round(2)
    )

accuracy = pd.DataFrame(tables)
accuracy = accuracy.reindex(POLICIES.keys())
accuracy = accuracy.rename(index=POLICIES)

regret = pd.DataFrame(regret_tables)
regret = regret.reindex(POLICIES.keys())
regret = regret.rename(index=POLICIES)

accuracy.index.name = None
regret.index.name = None

accuracy.to_csv(OUTPUT / "accuracy_table.csv")
regret.to_csv(OUTPUT / "regret_table.csv")

accuracy.to_html(OUTPUT / "accuracy_table.html")
regret.to_html(OUTPUT / "regret_table.html")

print("\nACCURACY (%): MEAN ± STD")
print(accuracy.to_string())

print("\nMEAN CUMULATIVE REGRET")
print(regret.to_string())

print("\nTables saved to:", OUTPUT)
