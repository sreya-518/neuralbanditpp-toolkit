from collections import deque

import numpy as np

from algorithms.neuralbandit1 import NeuralBandit1


class DriftAwareNeuralBandit(NeuralBandit1):

    def __init__(
        self,
        input_dim=384,
        n_arms=3,
        hidden_dim=25,
        gamma=0.05,
        learning_rate=0.1,
        seed=42,
        importance_clip=5.0,
        drift_gamma=0.3,
        drift_learning_rate=0.3,
        window_size=50,
        drift_threshold=0.15,
        recovery_rounds=100
    ):

        super().__init__(
            input_dim=input_dim,
            n_arms=n_arms,
            hidden_dim=hidden_dim,
            gamma=gamma,
            learning_rate=learning_rate,
            seed=seed,
            importance_clip=importance_clip
        )

        # Normal operating parameters
        self.base_gamma = gamma
        self.base_learning_rate = learning_rate

        # Parameters used during suspected drift
        self.drift_gamma = drift_gamma
        self.drift_learning_rate = drift_learning_rate

        # Drift detection parameters
        self.window_size = window_size
        self.drift_threshold = drift_threshold
        self.recovery_rounds = recovery_rounds

        # Store recent prediction errors
        self.errors = deque(
            maxlen=2 * window_size
        )

        # Track algorithm state
        self.round = 0
        self.drift_count = 0
        self.drift_events = []
        self.recovery_remaining = 0

    def detect_drift(self):

        if len(self.errors) < 2 * self.window_size:
            return False

        errors = np.array(self.errors)

        historical_error = errors[
            :self.window_size
        ].mean()

        recent_error = errors[
            self.window_size:
        ].mean()

        return (
            recent_error - historical_error
            > self.drift_threshold
        )

    def set_learning_rate(self, learning_rate):

        self.learning_rate = learning_rate

        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

    def activate_recovery(self):

        self.gamma = self.drift_gamma

        self.set_learning_rate(
            self.drift_learning_rate
        )

        self.recovery_remaining = (
            self.recovery_rounds
        )

        self.drift_count += 1
        self.drift_events.append(self.round)

        # Avoid repeatedly detecting the same change
        self.errors.clear()

    def deactivate_recovery(self):

        self.gamma = self.base_gamma

        self.set_learning_rate(
            self.base_learning_rate
        )

        self.recovery_remaining = 0
        self.errors.clear()

    def update(
        self,
        context,
        arm,
        reward,
        probability
    ):

        self.round += 1

        # Prediction before observing the update
        prediction = self.predict(context)[arm]

        # Signed prediction error:
        # positive means worse than predicted
        error = float(prediction - reward)

        # Perform the original NeuralBandit update
        loss = super().update(
            context,
            arm,
            reward,
            probability
        )

        if self.recovery_remaining > 0:

            self.recovery_remaining -= 1

            if self.recovery_remaining == 0:
                self.deactivate_recovery()

        else:

            self.errors.append(error)

            if self.detect_drift():
                self.activate_recovery()

        return loss
