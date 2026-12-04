
import time

import numpy as np
import pandas as pd


def run_bandit(
    bandit,
    environment,
    n_rounds=10000,
    algorithm_name="bandit",
    log_interval=1000
):

    records = []
    cumulative_reward = 0
    cumulative_regret = 0

    start = time.perf_counter()

    for t in range(n_rounds):

        # 1. Receive context and environment rewards
        context, rewards = environment.get_round(t)

        # 2. Select an arm using context only
        arm, probability = bandit.select_arm(context)

        # 3. Observe only the selected arm's reward
        reward = int(rewards[arm])

        # 4. Update the bandit
        bandit.update(
            context,
            arm,
            reward,
            probability
        )

        # 5. Evaluate performance
        oracle_reward = int(np.max(rewards))
        regret = oracle_reward - reward

        cumulative_reward += reward
        cumulative_regret += regret

        # 6. Record experiment results
        records.append({
            "algorithm": algorithm_name,
            "round": t + 1,
            "selected_arm": arm,
            "selection_probability": probability,
            "reward": reward,
            "oracle_reward": oracle_reward,
            "regret": regret,
            "cumulative_reward": cumulative_reward,
            "cumulative_regret": cumulative_regret,
            "cumulative_accuracy":
                cumulative_reward / (t + 1)
        })

        # 7. Print progress
        if (t + 1) % log_interval == 0:

            recent_accuracy = np.mean([
                row["reward"]
                for row in records[-log_interval:]
            ])

            print(
                f"{algorithm_name} | "
                f"Round {t + 1} | "
                f"Recent accuracy: "
                f"{recent_accuracy:.2%} | "
                f"Regret: {cumulative_regret}",
                flush=True
            )

    elapsed = time.perf_counter() - start

    results = pd.DataFrame(records)

    print(f"\n{algorithm_name} final results")
    print("Accuracy:", results["reward"].mean())
    print("Cumulative reward:", cumulative_reward)
    print("Cumulative regret:", cumulative_regret)
    print(f"Runtime: {elapsed:.2f} seconds")

    return results
