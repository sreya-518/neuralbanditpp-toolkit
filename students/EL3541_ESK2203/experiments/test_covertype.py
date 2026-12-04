import numpy as np

from experiments.covertype_environment import (
    CovertypeEnvironment
)


def main():

    stationary = CovertypeEnvironment(
        drift_interval=None,
        seed=42
    )

    nonstationary = CovertypeEnvironment(
        drift_interval=500000,
        seed=42
    )

    print("Dataset size:", stationary.n_samples)
    print("Input dimensions:", stationary.input_dim)
    print("Number of arms:", stationary.n_arms)
    print("Starting index:", stationary.start_index)

    rounds = [
        0,
        499999,
        500000,
        999999,
        1000000,
        1500000
    ]

    print("\nTesting concept drift:")

    for t in rounds:

        x1, r1 = stationary.get_round(t)
        x2, r2 = nonstationary.get_round(t)

        stationary_arm = int(np.argmax(r1))
        drift_arm = int(np.argmax(r2))

        expected_arm = (
            stationary_arm + t // 500000
        ) % 7

        assert x1.shape == (94,)
        assert np.array_equal(x1, x2)
        assert r1.sum() == 1
        assert r2.sum() == 1
        assert drift_arm == expected_arm

        print(
            f"Round {t:>8} | "
            f"Original arm: {stationary_arm} | "
            f"Drifted arm: {drift_arm}"
        )

    # Verify that the dataset loops correctly.
    x_first, r_first = stationary.get_round(0)

    x_loop, r_loop = stationary.get_round(
        stationary.n_samples
    )

    assert np.array_equal(x_first, x_loop)
    assert np.array_equal(r_first, r_loop)

    print("\nDataset looping test passed.")
    print("All environment tests passed.")


if __name__ == "__main__":
    main()