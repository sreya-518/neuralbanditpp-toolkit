import numpy as np

class LinUCB:
    def __init__(self, K=7, D=94, alpha=1.0, ridge=1.0, seed=67):
        self.K = K
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.A_inv = np.tile(np.eye(D) / ridge, (K, 1, 1))
        self.b = np.zeros((K, D))

    def mean_var(self, x_idx):
        cols = self.A_inv[:, :, x_idx]
        mean = np.einsum("kdi,kd->k", cols, self.b)
        var = cols[:, x_idx, :].sum(axis=(1, 2))
        return mean, var
    def select(self, x_idx):
        self.x = x_idx
        mean, var = self.mean_var(x_idx)
        return int(np.argmax(mean + self.alpha * np.sqrt(var)))

    def update(self, arm, reward):
        u = self.A_inv[arm][:, self.x].sum(axis=1)
        self.A_inv[arm] -= np.outer(u, u) / (1.0 + u[self.x].sum())
        self.b[arm][self.x] += reward

class CTS(LinUCB):
    def __init__(self, K=7, D=94, v=0.1, ridge=1.0, seed=67):
        super().__init__(K=K, D=D, alpha=0.0, ridge=ridge, seed=seed)
        self.v = v

    def select(self, x_idx):
        self.x = x_idx
        mean, var = self.mean_var(x_idx)
        sampled = mean + self.v * np.sqrt(var) * self.rng.standard_normal(self.K)
        return int(np.argmax(sampled))

class Banditron:
    def __init__(self, K=7, D=94, gamma=0.01, seed=67):
        self.K = K
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((K, D))

    def select(self, x_idx):
        self.x = x_idx
        self.greedy = int(self.W[:, x_idx].sum(axis=-1).argmax())
        arm = self.greedy
        if self.rng.random() < self.gamma:
            arm = self.rng.integers(self.K)
        self.propensity = self.gamma / self.K + (1 - self.gamma) * (arm == self.greedy)
        return arm

    def update(self, arm, reward):
        self.W[self.greedy, self.x] -= 1.0
        if reward:
            self.W[arm, self.x] += 1.0 / self.propensity