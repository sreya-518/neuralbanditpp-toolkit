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

    seed = 42
    n_rounds = 10000

    configurations = [
        (hidden_dim, learning_rate)
        for hidden_dim in [1, 5, 25, 50, 100]
        for learning_rate in [0.01, 0.1, 1.0]
    ]

    # Define the three algorithms.
    algorithms = {
        "NB1": lambda: NeuralBandit1(
            input_dim=3,
            n_arms=3,
            hidden_dim=25,
            gamma=0.1,
            learning_rate=0.01,
            seed=seed
        ),

        "NB2": lambda: NeuralBandit2(
            input_dim=3,
            n_arms=3,
            gamma=0.1,
            gamma_model=0.1,
            configurations=configurations,
            seed=seed
        ),

        "NB3": lambda: NeuralBandit3(
            input_dim=3,
            n_arms=3,
            gamma=0.1,
            gamma_model=0.1,
            configurations=configurations,
            seed=seed
        )
    }

    # Define the two experimental environments.
    scenarios = {
        "stationary": None,
        "nonstationary": 2000
    }

    all_results = []

    for scenario, drift_interval in scenarios.items():

        for algorithm_name, create_bandit in algorithms.items():

            print("\n" + "=" * 60)
            print(f"Algorithm: {algorithm_name}")
            print(f"Scenario: {scenario}")
            print("=" * 60)

            # Create a fresh environment.
            environment = SyntheticEnvironment(
                n_arms=3,
                drift_interval=drift_interval,
                seed=seed
            )

            # Create a fresh algorithm.
            bandit = create_bandit()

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

    # Combine the results from all six experiments.
    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    output_dir = Path("results/synthetic")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "comparison_results.csv"

    combined.to_csv(output_path, index=False)

    # Summarize the performance of each algorithm.
    summary = combined.groupby(
        ["algorithm", "scenario"]
    ).agg(
        accuracy=("reward", "mean"),
        cumulative_reward=("reward", "sum"),
        cumulative_regret=("regret", "sum")
    )

    print("\nFinal comparison:")
    print(summary)

    summary.to_csv(output_dir / "comparison_summary.csv")

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()