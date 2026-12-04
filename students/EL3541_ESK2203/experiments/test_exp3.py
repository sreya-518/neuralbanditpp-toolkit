import numpy as np
import time

from algorithms.exp3 import EXP3


def run_experiment(
    n_rounds=10000,
    seed=42
):

    rng = np.random.default_rng(seed + 1)

    exp3 = EXP3(
        n_models=3,
        gamma_model=0.1,
        seed=seed
    )

    # True reward probabilities of each model
    true_rewards = np.array([0.2, 0.5, 0.9])

    counts = np.zeros(3, dtype=int)
    total_reward = 0

    start = time.perf_counter()

    print("Initial probabilities:")
    print(exp3.probabilities().round(4))

    for t in range(n_rounds):

        model, probability = exp3.select_model()

        # Generate a binary reward
        reward = int(
            rng.random() < true_rewards[model]
        )

        exp3.update(
            model,
            reward,
            probability
        )

        counts[model] += 1
        total_reward += reward

        if (t + 1) % 1000 == 0:

            print(
                f"Round {t + 1:5d} | "
                f"Probabilities: "
                f"{exp3.probabilities().round(4)}"
            )

    elapsed = time.perf_counter() - start

    print("\nFinal results")
    print("True reward probabilities:", true_rewards)
    print("Selection probabilities:",
          exp3.probabilities().round(4))
    print("Selection counts:", counts)
    print("Average reward:", total_reward / n_rounds)
    print(f"Runtime: {elapsed:.2f} seconds")

    assert np.isclose(
        exp3.probabilities().sum(), 1.0
    )

    assert np.argmax(exp3.probabilities()) == 2

    print("\nEXP3 tests passed.")


if __name__ == "__main__":
    run_experiment()