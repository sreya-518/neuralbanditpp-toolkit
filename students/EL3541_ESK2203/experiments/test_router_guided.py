import numpy as np

from algorithms.router_guided_neuralbandit import (
    RouterGuidedNeuralBandit
)


def main():

    bandit = RouterGuidedNeuralBandit(
        input_dim=3,
        n_arms=3,
        seed=42
    )

    context = np.array([1.0, 0.0, 0.0])

    # Controlled predictions for testing
    bandit.predict = lambda x: np.array(
        [0.45, 0.35, 0.55]
    )

    # Test 1: Router guidance
    scores = bandit.routing_scores(
        context,
        router_arm=0
    )

    assert np.allclose(
        scores,
        [0.70, 0.35, 0.55]
    )

    assert np.argmax(scores) == 0

    print("Router guidance: PASSED")

    # Test 2: Action probabilities
    probabilities = bandit.action_probabilities(
        context,
        router_arm=0
    )

    assert np.isclose(probabilities.sum(), 1.0)
    assert np.argmax(probabilities) == 0

    print("Action probabilities: PASSED")

    # Test 3: Guidance reduction during recovery
    bandit.activate_recovery()

    assert np.isclose(
        bandit.current_guidance_bonus(),
        0.05
    )

    scores = bandit.routing_scores(
        context,
        router_arm=0
    )

    assert np.allclose(
        scores,
        [0.50, 0.35, 0.55]
    )

    assert np.argmax(scores) == 2

    print("Adaptive guidance: PASSED")

    # Test 4: Restore normal guidance
    bandit.deactivate_recovery()

    assert np.isclose(
        bandit.current_guidance_bonus(),
        0.25
    )

    print("Guidance restoration: PASSED")

    # Test 5: Disable drift awareness
    guided_only = RouterGuidedNeuralBandit(
        input_dim=3,
        n_arms=3,
        drift_enabled=False,
        seed=42
    )

    guided_only.errors.extend(
        [0.1] * 50 + [0.4] * 50
    )

    assert not guided_only.detect_drift()

    print("Drift-disabled control: PASSED")

    # Test 6: Actual online learning
    for _ in range(200):

        arm, probability = guided_only.select_arm(
            context,
            router_arm=0
        )

        reward = int(arm == 0)

        loss = guided_only.update(
            context,
            arm,
            reward,
            probability
        )

        assert np.isfinite(loss)

    assert guided_only.drift_count == 0

    print("Online learning: PASSED")

    print("\nAll router-guided tests passed.")


if __name__ == "__main__":
    main()
