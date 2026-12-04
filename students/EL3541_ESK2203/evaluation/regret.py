import numpy as np


def instantaneous_regret(rewards, selected_arm):
    """
    Regret relative to a per-round oracle.
    """

    rewards = np.asarray(rewards)

    if rewards.ndim != 1 or rewards.size == 0:
        raise ValueError("Invalid reward vector")

    if not np.isin(rewards, [0, 1]).all():
        raise ValueError("Rewards must be binary")

    if not 0 <= selected_arm < len(rewards):
        raise ValueError("Invalid arm")

    oracle_reward = np.max(rewards)
    selected_reward = rewards[selected_arm]

    return float(oracle_reward - selected_reward)


def cumulative_regret(regrets):
    """
    Return cumulative regret at every round.
    """

    return np.cumsum(regrets)


if __name__ == "__main__":

    rewards = [0, 1, 0]

    assert instantaneous_regret(rewards, 0) == 1
    assert instantaneous_regret(rewards, 1) == 0
    assert instantaneous_regret(rewards, 2) == 1

    assert np.array_equal(
        cumulative_regret([1, 0, 1, 1]),
        [1, 1, 2, 3]
    )

    print("All regret tests passed.")
