import numpy as np

class EXP3:
    def __init__(self, M, gamma = 0.1, beta = 1.0, seed = 67):
        self.M = M
        self.gamma = gamma
        self.beta = beta
        self.rng = np.random.default_rng(seed)
        self.logw = np.zeros(M)

    def probs(self):
        w = np.exp(self.logw - self.logw.max())
        return (1 - self.gamma) * w / w.sum() + self.gamma / self.M

    def draw(self):
        self.p = self.probs()
        self.m = min(np.searchsorted(np.cumsum(self.p), self.rng.random()), self.M - 1)
        return self.m

    def update(self, reward):
        self.logw *= self.beta
        self.logw[self.m] += self.gamma * reward / (self.p[self.m] * self.M)
