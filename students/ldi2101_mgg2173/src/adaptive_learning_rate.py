import numpy as np


class RewardDropDetector:
    """
    Detects concept drift from a sudden drop in the observed reward.

    It compares a fast and a slow exponential moving average (EMA) of the
    reward. An alarm is raised when the fast EMA falls more than `threshold`
    below the slow EMA. After an alarm, the detector waits `cooldown` rounds
    and then takes the current level as the new reference.

    The reward is used instead of the prediction error of a single round
    because its moving averages are much less noisy: with a_fast = 1/1000,
    the standard deviation of the fast EMA is approximately 0.011.
    """

    def __init__(self, a_fast=1/1_000, a_slow=1/20_000, threshold=0.10,
                 warmup=5_000, cooldown=10_000):
        self.a_fast = a_fast
        self.a_slow = a_slow
        self.threshold = threshold
        self.warmup = warmup
        self.cooldown = cooldown

        self.fast = None
        self.slow = None
        self.n_observations = 0
        self.remaining_cooldown = 0

    def update(self, reward):
        """Update the moving averages and return True if drift is detected."""
        self.n_observations += 1

        if self.fast is None:
            self.fast = self.slow = float(reward)
            return False

        self.fast += self.a_fast * (reward - self.fast)
        self.slow += self.a_slow * (reward - self.slow)

        if self.remaining_cooldown > 0:
            self.remaining_cooldown -= 1
            if self.remaining_cooldown == 0:
                # New reference level after the cooldown
                self.slow = self.fast
            return False

        if self.n_observations > self.warmup and self.slow - self.fast > self.threshold:
            self.slow = self.fast
            self.remaining_cooldown = self.cooldown
            return True

        return False


class DriftAdaptiveLearningRate:
    """
    Learning-rate schedule driven by drift alarms.

    The learning rate equals `base_lr` until an alarm is raised. At each
    alarm it jumps to `max_lr` and then decreases linearly back to
    `base_lr` over `boost_rounds` rounds.
    """

    def __init__(self, base_lr=0.01, max_lr=0.1, boost_rounds=100_000, detector=None):
        if not 0 < base_lr <= max_lr:
            raise ValueError("Require 0 < base_lr <= max_lr.")
        self.base_lr = base_lr
        self.max_lr = max_lr
        self.boost_rounds = boost_rounds
        self.detector = detector if detector is not None else RewardDropDetector()
        self.rounds_since_alarm = None

    def update(self, reward):
        """Update the detector with the observed reward and return (learning_rate, alarm)."""
        alarm = self.detector.update(reward)

        if alarm:
            self.rounds_since_alarm = 0
        elif self.rounds_since_alarm is not None:
            self.rounds_since_alarm += 1

        if self.rounds_since_alarm is None or self.rounds_since_alarm >= self.boost_rounds:
            learning_rate = self.base_lr
        else:
            fraction = 1 - self.rounds_since_alarm / self.boost_rounds
            learning_rate = self.base_lr + (self.max_lr - self.base_lr) * fraction

        return learning_rate, alarm
