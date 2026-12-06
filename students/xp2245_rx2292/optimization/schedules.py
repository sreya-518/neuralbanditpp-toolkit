"""Learning-rate schedules. The learning rate used each round is base_lr * schedule.multiplier(t)."""
import numpy as np


class ConstantLR:
    """Baseline: fixed learning rate (multiplier 1)."""
    def multiplier(self, t):
        return 1.0

    def observe(self, t, reward):
        return False                      # never restarts


class CosineWarmRestarts:
    """Cosine annealing with periodic warm restarts (Loshchilov & Hutter, 2017).

    Within each period the multiplier decays from 1 to `eta_min_ratio` along a cosine, then jumps
    back to 1. The floor keeps the learning rate from reaching zero on an endless data stream.
    """
    def __init__(self, period=100_000, eta_min_ratio=0.1):
        self.period, self.eta_min = period, eta_min_ratio

    def multiplier(self, t):
        phase = (t % self.period) / self.period
        return self.eta_min + 0.5 * (1 - self.eta_min) * (1 + np.cos(np.pi * phase))

    def observe(self, t, reward):
        return (t + 1) % self.period == 0      # a new period starts at the next round


class DriftTriggeredRestarts:
    """Warm restarts triggered by a drop in reward instead of a fixed timer.

    Keeps a moving average of the agent's reward over `window` rounds. When it falls more than
    `drop` below its best value since the last restart, the schedule restarts: the multiplier
    jumps to 1 and decays along a cosine to `eta_min_ratio` over `decay_rounds`, then stays there.
    It needs no knowledge of when the data changes.
    """
    def __init__(self, decay_rounds=100_000, eta_min_ratio=0.1, window=5_000, drop=0.10):
        self.decay, self.eta_min = decay_rounds, eta_min_ratio
        self.window, self.drop = window, drop
        self.buffer = np.zeros(window)
        self.count, self.total, self.best, self.last_restart = 0, 0.0, -1.0, 0
        self.restart_rounds = []

    def multiplier(self, t):
        phase = min(t - self.last_restart, self.decay) / self.decay
        return self.eta_min + 0.5 * (1 - self.eta_min) * (1 + np.cos(np.pi * phase))

    def observe(self, t, reward):
        i = self.count % self.window
        self.total += reward - self.buffer[i]
        self.buffer[i] = reward
        self.count += 1
        if self.count < self.window:
            return False
        average = self.total / self.window
        self.best = max(self.best, average)
        if self.best - average > self.drop and t + 1 - self.last_restart > self.window:
            self.last_restart, self.best = t + 1, -1.0
            self.count, self.total, self.buffer[:] = 0, 0.0, 0.0
            self.restart_rounds.append(t + 1)
            return True
        return False
