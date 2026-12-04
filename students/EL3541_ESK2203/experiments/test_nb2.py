import time

import numpy as np
import torch

from algorithms.neuralbandit2 import NeuralBandit2
from evaluation.regret import instantaneous_regret
from experiments.test_nb1 import plot_results


def run_experiment(
    n_rounds=10000,
    seed=42
):

    torch.set_num_threads(1)

    rng = np.random.default_rng(seed)

    # Start with a small committee
    configurations = [
        (hidden_dim, learning_rate)
        for hidden_dim in [1, 5, 25, 50, 100]
        for learning_rate in [0.01, 0.1, 1.0]
    ]

    bandit = NeuralBandit2(
        input_dim=3,
        n_arms=3,
        gamma=0.1,
        gamma_model=0.1,
        configurations=configurations,
        seed=seed
    )

    rewards_history = []
    regret_history = []

    start = time.perf_counter()

    for t in range(n_rounds):

        domain = int(rng.integers(0, 3))

        context = np.zeros(3, dtype=np.float32)
        context[domain] = 1.0

        rewards = np.zeros(3, dtype=int)
        rewards[domain] = 1

        # Make a routing decision
        arm, probability = bandit.select_arm(context)

        # Reveal only the selected reward
        reward = int(rewards[arm])

        # Train NB2 and update EXP3
        bandit.update(
            context,
            arm,
            reward,
            probability
        )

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

            print(
                "Configuration probabilities:",
                bandit.model_probabilities().round(4)
            )

    elapsed = time.perf_counter() - start

    print("\nFinal results")
    print("Overall accuracy:", np.mean(rewards_history))
    print("Cumulative reward:", sum(rewards_history))
    print("Cumulative regret:", sum(regret_history))
    print(f"Runtime: {elapsed:.2f} seconds")

    print("\nConfiguration selection counts:")
    print(bandit.model_counts)

    print("\nFinal configuration probabilities:")
    print(bandit.model_probabilities().round(4))

    print("\nLearned reward predictions:")

    for i, model in enumerate(bandit.models):

        print(
            f"\nConfiguration {i}: "
            f"{configurations[i]}"
        )

        for domain in range(3):

            context = np.zeros(3, dtype=np.float32)
            context[domain] = 1.0

            print(
                f"Context {domain}:",
                model.predict(context).round(3)
            )

    return rewards_history, regret_history


if __name__ == "__main__":

    rewards, regrets = run_experiment()