import numpy as np


class Exp3:
    def __init__(self, n_arms, gamma):
        self.n_arms = n_arms
        self.gamma = gamma
        self.log_weights = np.zeros(n_arms)

    def probabilities(self):
        log_w = self.log_weights - self.log_weights.max()
        w = np.exp(log_w)
        return (1.0 - self.gamma) * w / w.sum() + self.gamma / self.n_arms

    def update(self, arm, reward, probability):
        self.log_weights[arm] += self.gamma * reward / (probability * self.n_arms)
