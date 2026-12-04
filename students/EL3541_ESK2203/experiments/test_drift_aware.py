import numpy as np

from algorithms.drift_aware_neuralbandit import (
    DriftAwareNeuralBandit
)


def main():

    bandit = DriftAwareNeuralBandit(
        input_dim=3,
        n_arms=3,
        seed=42
    )

    context = np.array([1.0, 0.0, 0.0])

    # Test 1: Normal operation

    assert bandit.gamma == 0.05

    probabilities = bandit.action_probabilities(
        context
    )

    assert np.isclose(probabilities.sum(), 1.0)

    print("Normal operation: PASSED")

    # Test 2: Stable prediction errors

    bandit.errors.extend([0.1] * 100)

    assert not bandit.detect_drift()

    print("Stable environment: PASSED")

    # Test 3: Simulated increase in errors

    bandit.errors.clear()

    bandit.errors.extend(
        [0.1] * 50 + [0.4] * 50
    )

    assert bandit.detect_drift()

    print("Drift detection: PASSED")

    # Test 4: Recovery activation

    bandit.activate_recovery()

    assert bandit.gamma == 0.3
    assert bandit.learning_rate == 0.3
    assert bandit.drift_count == 1

    print("Recovery activation: PASSED")

    # Test 5: Complete recovery period

    for _ in range(100):

        arm, probability = bandit.select_arm(
            context
        )

        loss = bandit.update(
            context,
            arm,
            1,
            probability
        )

        assert np.isfinite(loss)

    assert bandit.gamma == 0.05
    assert bandit.learning_rate == 0.1
    assert bandit.recovery_remaining == 0

    print("Recovery completion: PASSED")

    print("\nAll drift-aware tests passed.")


if __name__ == "__main__":
    main()
