from pathlib import Path

import pandas as pd
import torch

from algorithms.neuralbandit1 import NeuralBandit1
from algorithms.neuralbandit2 import NeuralBandit2
from algorithms.neuralbandit3 import NeuralBandit3

from experiments.environment import SyntheticEnvironment
from experiments.runner import run_bandit


def main():

    torch.set_num_threads(1)

    seeds = [42, 43, 44, 45, 46]
    n_rounds = 10000

    configurations = [
        (hidden_dim, learning_rate)
        for hidden_dim in [1, 5, 25, 50, 100]
        for learning_rate in [0.01, 0.1, 1.0]
    ]

    algorithms = {
        "NB1": lambda seed: NeuralBandit1(
            input_dim=3,
            n_arms=3,
            hidden_dim=25,
            gamma=0.1,
            learning_rate=0.01,
            seed=seed
        ),

        "NB2": lambda seed: NeuralBandit2(
            input_dim=3,
            n_arms=3,
            gamma=0.1,
            gamma_model=0.1,
            configurations=configurations,
            seed=seed
        ),

        "NB3": lambda seed: NeuralBandit3(
            input_dim=3,
            n_arms=3,
            gamma=0.1,
            gamma_model=0.1,
            configurations=configurations,
            seed=seed
        )
    }

    scenarios = {
        "stationary": None,
        "nonstationary": 2000
    }

    output_dir = Path("results/multiseed")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    experiment_count = 0

    total_experiments = (
        len(seeds)
        * len(algorithms)
        * len(scenarios)
    )

    for seed in seeds:

        for scenario, drift_interval in scenarios.items():

            for algorithm_name, create_bandit in algorithms.items():

                experiment_count += 1

                print("\n" + "=" * 60)
                print(
                    f"Experiment {experiment_count}"
                    f"/{total_experiments}"
                )
                print(f"Seed: {seed}")
                print(f"Algorithm: {algorithm_name}")
                print(f"Scenario: {scenario}")
                print("=" * 60)

                environment = SyntheticEnvironment(
                    n_arms=3,
                    drift_interval=drift_interval,
                    seed=seed
                )

                bandit = create_bandit(seed)

                results = run_bandit(
                    bandit=bandit,
                    environment=environment,
                    n_rounds=n_rounds,
                    algorithm_name=algorithm_name,
                    log_interval=1000
                )

                results["scenario"] = scenario
                results["seed"] = seed

                all_results.append(results)

                # Save each completed experiment.
                results.to_csv(
                    output_dir /
                    f"{algorithm_name}_{scenario}_{seed}.csv",
                    index=False
                )

    # Combine all experimental results.
    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    combined.to_csv(
        output_dir / "multiseed_results.csv",
        index=False
    )

    # Calculate performance for each individual seed.
    per_seed = combined.groupby(
        ["algorithm", "scenario", "seed"]
    ).agg(
        accuracy=("reward", "mean"),
        cumulative_reward=("reward", "sum"),
        cumulative_regret=("regret", "sum")
    ).reset_index()

    per_seed.to_csv(
        output_dir / "per_seed_summary.csv",
        index=False
    )

    # Calculate average performance across seeds.
    summary = per_seed.groupby(
        ["algorithm", "scenario"]
    ).agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        mean_reward=("cumulative_reward", "mean"),
        std_reward=("cumulative_reward", "std"),
        mean_regret=("cumulative_regret", "mean"),
        std_regret=("cumulative_regret", "std")
    )

    summary.to_csv(
        output_dir / "multiseed_summary.csv"
    )

    print("\nFinal multiple-seed comparison:")
    print(summary.to_string())

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()