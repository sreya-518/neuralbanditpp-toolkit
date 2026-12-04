from pathlib import Path

import numpy as np
import pandas as pd
import torch

from algorithms.neuralbandit1 import NeuralBandit1
from algorithms.drift_aware_neuralbandit import (
    DriftAwareNeuralBandit
)
from experiments.environment import SyntheticEnvironment


N_ROUNDS = 10000
DRIFT_INTERVAL = 2000
SEEDS = [42, 43, 44, 45, 46]

OUTPUT = Path("results/drift_aware/synthetic")


def build_policy(name, seed):

    common = {
        "input_dim": 3,
        "n_arms": 3,
        "hidden_dim": 25,
        "learning_rate": 0.1,
        "seed": seed,
        "importance_clip": 5.0
    }

    if name == "NB1_original":

        return NeuralBandit1(
            gamma=0.005,
            **common
        )

    elif name == "NB1_moderate":

        return NeuralBandit1(
            gamma=0.05,
            **common
        )

    elif name == "NB1_high":

        return NeuralBandit1(
            gamma=0.3,
            **common
        )

    elif name == "DA_NB":

        return DriftAwareNeuralBandit(
            gamma=0.05,
            drift_gamma=0.3,
            drift_learning_rate=0.3,
            window_size=50,
            drift_threshold=0.15,
            recovery_rounds=100,
            **common
        )

    raise ValueError(f"Unknown policy: {name}")


def run_experiment(name, scenario, seed):

    drift_interval = (
        DRIFT_INTERVAL
        if scenario == "nonstationary"
        else None
    )

    environment = SyntheticEnvironment(
        n_arms=3,
        drift_interval=drift_interval,
        seed=seed
    )

    policy = build_policy(name, seed)

    records = []

    cumulative_reward = 0
    cumulative_regret = 0

    for t in range(N_ROUNDS):

        context, rewards = environment.get_round(t)

        # Record the parameters used for this decision
        gamma_used = policy.gamma
        lr_used = policy.learning_rate

        arm, probability = policy.select_arm(context)

        reward = int(rewards[arm])

        previous_drift_count = getattr(
            policy, "drift_count", 0
        )

        loss = policy.update(
            context,
            arm,
            reward,
            probability
        )

        assert np.isfinite(loss)

        drift_detected = (
            getattr(policy, "drift_count", 0)
            > previous_drift_count
        )

        oracle_reward = int(np.max(rewards))

        regret = oracle_reward - reward

        cumulative_reward += reward
        cumulative_regret += regret

        records.append({
            "algorithm": name,
            "scenario": scenario,
            "seed": seed,
            "round": t + 1,
            "selected_arm": arm,
            "reward": reward,
            "regret": regret,
            "cumulative_reward": cumulative_reward,
            "cumulative_regret": cumulative_regret,
            "gamma": gamma_used,
            "learning_rate": lr_used,
            "drift_detected": drift_detected
        })

    df = pd.DataFrame(records)

    # Accuracy during the first 200 rounds
    # following each actual environmental change.
    post_drift_accuracy = np.nan

    if scenario == "nonstationary":

        post_drift_rewards = []

        for change in range(
            DRIFT_INTERVAL,
            N_ROUNDS,
            DRIFT_INTERVAL
        ):

            post_drift_rewards.extend(
                df["reward"].iloc[
                    change:change + 200
                ].tolist()
            )

        post_drift_accuracy = np.mean(
            post_drift_rewards
        )

    summary = {
        "algorithm": name,
        "scenario": scenario,
        "seed": seed,
        "accuracy": df["reward"].mean(),
        "total_reward": cumulative_reward,
        "final_regret": cumulative_regret,
        "post_drift_accuracy": post_drift_accuracy,
        "drift_detections": getattr(
            policy, "drift_count", 0
        )
    }

    return df, summary


def main():

    torch.set_num_threads(1)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    algorithms = [
        "NB1_original",
        "NB1_moderate",
        "NB1_high",
        "DA_NB"
    ]

    scenarios = [
        "stationary",
        "nonstationary"
    ]

    summaries = []

    for scenario in scenarios:

        for seed in SEEDS:

            for name in algorithms:

                df, summary = run_experiment(
                    name,
                    scenario,
                    seed
                )

                summaries.append(summary)

                filename = (
                    f"{name}_{scenario}_{seed}.csv"
                )

                df.to_csv(
                    OUTPUT / filename,
                    index=False
                )

                print(
                    f"{name:15s} | "
                    f"{scenario:14s} | "
                    f"seed={seed} | "
                    f"accuracy={summary['accuracy']:.4f} | "
                    f"regret={summary['final_regret']} | "
                    f"detections={summary['drift_detections']}",
                    flush=True
                )

    runs = pd.DataFrame(summaries)

    runs.to_csv(
        OUTPUT / "per_seed_summary.csv",
        index=False
    )

    comparison = runs.groupby(
        ["algorithm", "scenario"]
    ).agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        mean_regret=("final_regret", "mean"),
        mean_post_drift_accuracy=(
            "post_drift_accuracy", "mean"
        ),
        mean_detections=(
            "drift_detections", "mean"
        )
    )

    comparison.to_csv(
        OUTPUT / "comparison_summary.csv"
    )

    print("\nFinal comparison:\n")

    print(comparison.round(4).to_string())

    print(f"\nResults saved to {OUTPUT}")


if __name__ == "__main__":
    main()
