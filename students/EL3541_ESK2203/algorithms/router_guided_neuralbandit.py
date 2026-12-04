import numpy as np

from algorithms.drift_aware_neuralbandit import (
    DriftAwareNeuralBandit
)


class RouterGuidedNeuralBandit(DriftAwareNeuralBandit):

    def __init__(
        self,
        guidance_bonus=0.25,
        recovery_guidance_bonus=0.05,
        drift_enabled=True,
        **kwargs
    ):

        super().__init__(**kwargs)

        if guidance_bonus < 0:
            raise ValueError("Invalid guidance bonus")

        if recovery_guidance_bonus < 0:
            raise ValueError("Invalid recovery guidance bonus")

        self.guidance_bonus = guidance_bonus
        self.recovery_guidance_bonus = (
            recovery_guidance_bonus
        )

        self.drift_enabled = drift_enabled

    def current_guidance_bonus(self):

        if self.recovery_remaining > 0:
            return self.recovery_guidance_bonus

        return self.guidance_bonus

    def routing_scores(self, context, router_arm):

        if not 0 <= router_arm < self.n_arms:
            raise ValueError("Invalid router recommendation")

        # Original neural reward predictions
        scores = self.predict(context).copy()

        # Add guidance to the recommended model
        scores[router_arm] += (
            self.current_guidance_bonus()
        )

        return scores

    def action_probabilities(
        self,
        context,
        router_arm
    ):

        scores = self.routing_scores(
            context,
            router_arm
        )

        best_arm = int(np.argmax(scores))

        probabilities = np.full(
            self.n_arms,
            self.gamma / self.n_arms
        )

        probabilities[best_arm] += (
            1 - self.gamma
        )

        return probabilities

    def select_arm(self, context, router_arm):

        probabilities = self.action_probabilities(
            context,
            router_arm
        )

        arm = int(
            self.rng.choice(
                self.n_arms,
                p=probabilities
            )
        )

        return arm, float(probabilities[arm])

    def detect_drift(self):

        if not self.drift_enabled:
            return False

        return super().detect_drift()
