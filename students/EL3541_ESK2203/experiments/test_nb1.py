import time

import numpy as np
import torch
import matplotlib.pyplot as plt

from algorithms.neuralbandit1 import NeuralBandit1
from evaluation.regret import (
    instantaneous_regret,
    cumulative_regret
)


def run_experiment(
    n_rounds=10000,
    seed=42
):

    torch.set_num_threads(1)

    rng = np.random.default_rng(seed)

    bandit = NeuralBandit1(
        input_dim=3,
        n_arms=3,
        hidden_dim=25,
        gamma=0.1,
        learning_rate=0.1,
        seed=seed
    )

    rewards_history = []
    regret_history = []

    start = time.perf_counter()

    for t in range(n_rounds):

        # Generate a synthetic context
        domain = int(rng.integers(0, 3))

        context = np.zeros(3, dtype=np.float32)
        context[domain] = 1.0

        # Correct arm depends on the context
        rewards = np.zeros(3, dtype=int)
        rewards[domain] = 1

        # Select an arm
        arm, probability = bandit.select_arm(context)

        # Reveal only selected reward
        reward = int(rewards[arm])

        # Update selected network
        bandit.update(
            context,
            arm,
            reward,
            probability
        )

        # Record evaluation metrics
        rewards_history.append(reward)

        regret_history.append(
            instantaneous_regret(rewards, arm)
        )

        if (t + 1) % 1000 == 0:

            recent_accuracy = np.mean(
                rewards_history[-1000:]
            )

            print(
                f"Round {t + 1:5d} | "
                f"Accuracy: {recent_accuracy:.2%} | "
                f"Regret: {sum(regret_history):.0f}",
                flush=True
            )

    elapsed = time.perf_counter() - start

    print("\nFinal results")
    print("Overall accuracy:", np.mean(rewards_history))
    print("Cumulative reward:", sum(rewards_history))
    print("Cumulative regret:", sum(regret_history))
    print(f"Runtime: {elapsed:.2f} seconds")

    print("\nLearned reward predictions:")

    for domain in range(3):
        context = np.zeros(3, dtype=np.float32)
        context[domain] = 1.0

        print(
            f"Context {domain}:",
            bandit.predict(context).round(3)
        )

    return rewards_history, regret_history


def plot_results(rewards, regrets):

    window = 200

    rolling_accuracy = np.convolve(
        rewards,
        np.ones(window) / window,
        mode="valid"
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        np.arange(window, len(rewards) + 1),
        rolling_accuracy,
        label="NeuralBandit1"
    )

    plt.axhline(
        1 / 3,
        linestyle="--",
        label="Random selection (expected)"
    )

    plt.axhline(
        1,
        linestyle="--",
        label="Oracle"
    )

    plt.xlabel("Round")
    plt.ylabel("Rolling accuracy")
    plt.title("NeuralBandit1 Learning Performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig("nb1_accuracy.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 5))

    plt.plot(
        np.arange(1, len(regrets) + 1),
        cumulative_regret(regrets),
        label="NeuralBandit1"
    )

    plt.xlabel("Round")
    plt.ylabel("Cumulative regret")
    plt.title("NeuralBandit1 Cumulative Regret")
    plt.legend()
    plt.tight_layout()
    plt.savefig("nb1_regret.png", dpi=150)
    plt.close()


if __name__ == "__main__":

    rewards, regrets = run_experiment()

    plot_results(rewards, regrets)
