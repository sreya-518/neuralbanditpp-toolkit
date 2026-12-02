from pathlib import Path
import csv
from collections import defaultdict
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent

def report(title, filename, model, env, accuracy, regret):
    with (ROOT / filename).open(newline="") as f:
        rows = list(csv.DictReader(f))

    groups = defaultdict(list)
    regrets = defaultdict(list)

    for row in rows:
        key = (row[model], row[env])
        groups[key].append(float(row[accuracy]) * 100)
        regrets[key].append(float(row[regret]))

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    averages = defaultdict(list)
    average_regrets = defaultdict(list)

    for (method, environment), values in sorted(groups.items()):
        avg = mean(values)
        sd = stdev(values) if len(values) > 1 else 0
        averages[method].append(avg)
        average_regrets[method].append(mean(regrets[(method, environment)]))
        print(f"{method:28s} {environment:18s} "
              f"{avg:.2f}% +/- {sd:.2f}% (n={len(values)})")

    print("\nMean accuracy across environments:")
    for method, values in sorted(averages.items()):
        print(f"{method}: {mean(values):.2f}%")

    return groups, averages, average_regrets

_, aware, regret = report(
    "RegimeAware-NB: Final Evaluation",
    "04_Final_Evaluation/Combined_Final_Results.csv",
    "method", "mode", "accuracy", "oracle_regret"
)

if "NB3" in regret and "RegimeAware-NB" in regret:
    reduction = 100 * (
        1 - mean(regret["RegimeAware-NB"]) / mean(regret["NB3"])
    )
    print(f"\nOracle regret reduction vs NB3: {reduction:.1f}%")

report(
    "RegimeLibrary: Covertype Evaluation",
    "08_RegimeLibrary/expB_main.csv",
    "agent", "kind", "acc", "regret"
)

groups, _, _ = report(
    "Reward-Only Recurrent Meta-Learning",
    "09_Recurrent_MetaLearning/final_reward_only_results/final_test_results.csv",
    "model", "environment", "accuracy", "regret"
)

print("\nStructured benchmark: stationary and cyclic drift")
structured = defaultdict(list)

for (model, environment), values in groups.items():
    if environment == "stationary" or environment.startswith("cyclic"):
        structured[model].append(mean(values))

for model, values in structured.items():
    print(f"{model}: {mean(values):.2f}%")

print("\nSaved-results reproduction completed.")
print("No model training or new experimental runs were performed.")
