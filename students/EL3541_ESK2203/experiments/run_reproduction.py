import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from algorithms.neuralbandit1 import NeuralBandit1
from algorithms.neuralbandit2 import NeuralBandit2
from algorithms.neuralbandit3 import NeuralBandit3

from experiments.covertype_environment import (
    CovertypeEnvironment
)


CONFIGURATIONS = [
    (hidden_dim, learning_rate)
    for hidden_dim in [1, 5, 25, 50, 100]
    for learning_rate in [0.01, 0.1, 1.0]
]


def create_bandit(name, seed):

    common = {
        "input_dim": 94,
        "n_arms": 7,
        "gamma": 0.005,
        "seed": seed,
        "importance_clip": None
    }

    if name == "NB1":

        return NeuralBandit1(
            **common,
            hidden_dim=25,
            learning_rate=0.01
        )

    if name == "NB2":

        return NeuralBandit2(
            **common,
            gamma_model=0.1,
            configurations=CONFIGURATIONS
        )

    if name == "NB3":

        return NeuralBandit3(
            **common,
            gamma_model=0.1,
            configurations=CONFIGURATIONS
        )

    raise ValueError(f"Unknown algorithm: {name}")


def run_experiment(
    name,
    scenario,
    seed,
    n_rounds,
    log_interval
):

    drift_interval = (
        None if scenario == "stationary"
        else 500000
    )

    environment = CovertypeEnvironment(
        drift_interval=drift_interval,
        seed=seed
    )

    bandit = create_bandit(name, seed)

    rewards = np.zeros(
        n_rounds,
        dtype=np.uint8
    )

    cumulative_reward = 0

    records = []

    start = time.perf_counter()

    print("\n" + "=" * 60)
    print("Algorithm:", name)
    print("Scenario:", scenario)
    print("Seed:", seed)
    print("Rounds:", n_rounds)
    print("=" * 60)

    for t in range(n_rounds):

        context, reward_vector = (
            environment.get_round(t)
        )

        arm, probability = (
            bandit.select_arm(context)
        )

        reward = int(reward_vector[arm])

        loss = bandit.update(
            context,
            arm,
            reward,
            probability
        )

        if not np.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at round {t + 1}"
            )

        rewards[t] = reward
        cumulative_reward += reward

        current_round = t + 1

        if (
            current_round % log_interval == 0
            or current_round == n_rounds
        ):

            window_start = (
                (t // log_interval) * log_interval
            )

            recent_accuracy = rewards[
                window_start:current_round
            ].mean()

            oracle_regret = (
                current_round - cumulative_reward
            )

            reference_regret = (
                0.93 * current_round
                - cumulative_reward
            )

            elapsed = (
                time.perf_counter() - start
            )

            eta = (
                elapsed / current_round
                * (n_rounds - current_round)
            )

            records.append({
                "algorithm": name,
                "scenario": scenario,
                "seed": seed,
                "round": current_round,
                "recent_accuracy": recent_accuracy,
                "cumulative_accuracy":
                    cumulative_reward / current_round,
                "cumulative_reward": cumulative_reward,
                "oracle_regret": oracle_regret,
                "reference_regret_93": reference_regret,
                "elapsed_seconds": elapsed
            })

            print(
                f"{name} | "
                f"Round {current_round:,} | "
                f"Recent accuracy: "
                f"{recent_accuracy:.2%} | "
                f"Oracle regret: {oracle_regret:,} | "
                f"ETA: {eta / 60:.1f} min",
                flush=True
            )

    elapsed = time.perf_counter() - start

    tail_window = min(100000, n_rounds)

    summary = {
        "algorithm": name,
        "scenario": scenario,
        "seed": seed,
        "n_rounds": n_rounds,
        "accuracy": rewards.mean(),
        "tail_window": tail_window,
        "tail_accuracy": rewards[-tail_window:].mean(),
        "cumulative_reward": cumulative_reward,
        "oracle_regret":
            n_rounds - cumulative_reward,
        "reference_regret_93":
            0.93 * n_rounds - cumulative_reward,
        "runtime_seconds": elapsed
    }

    print("\nFinal results:")

    for key, value in summary.items():
        print(f"{key}: {value}")

    return pd.DataFrame(records), summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rounds",
        type=int,
        default=100000
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42]
    )

    parser.add_argument(
        "--scenario",
        choices=[
            "stationary",
            "nonstationary",
            "both"
        ],
        default="stationary"
    )

    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=["NB1", "NB2", "NB3"],
        default=["NB1", "NB2", "NB3"]
    )

    parser.add_argument(
        "--log-interval",
        type=int,
        default=10000
    )

    args = parser.parse_args()

    if args.rounds <= 0 or args.log_interval <= 0:
        parser.error(
            "Rounds and log interval must be positive"
        )

    torch.set_num_threads(1)

    scenarios = (
        ["stationary", "nonstationary"]
        if args.scenario == "both"
        else [args.scenario]
    )

    if (
        "nonstationary" in scenarios
        and args.rounds <= 500000
    ):
        parser.error(
            "Nonstationary experiments need more "
            "than 500000 rounds to experience drift"
        )

    output_dir = Path(
        f"results/reproduction/{args.rounds}_rounds"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summaries = []

    for seed in args.seeds:

        for scenario in scenarios:

            for name in args.algorithms:

                records, summary = run_experiment(
                    name=name,
                    scenario=scenario,
                    seed=seed,
                    n_rounds=args.rounds,
                    log_interval=args.log_interval
                )

                filename = (
                    f"{name}_{scenario}_{seed}.csv"
                )

                records.to_csv(
                    output_dir / filename,
                    index=False
                )

                summaries.append(summary)

                pd.DataFrame(summaries).to_csv(
                    output_dir / "per_seed_summary.csv",
                    index=False
                )

    results = pd.DataFrame(summaries)

    comparison = results.groupby(
        ["algorithm", "scenario"]
    ).agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        mean_tail_accuracy=("tail_accuracy", "mean"),
        mean_reward=("cumulative_reward", "mean"),
        mean_oracle_regret=("oracle_regret", "mean"),
        mean_reference_regret_93=(
            "reference_regret_93", "mean"
        ),
        mean_runtime=("runtime_seconds", "mean")
    )

    comparison.to_csv(
        output_dir / "comparison_summary.csv"
    )

    print("\nFinal comparison:")
    print(comparison.to_string())

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
