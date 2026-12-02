import numpy as np
from ncb.nb1 import NB1
from ncb.exp3 import EXP3

H_GRID = [1, 5, 25, 50, 100]
LR_GRID = [0.01, 0.1, 1.0]

class NB3:
    def __init__(self, K=7, D=94, gamma=0.005, exp3_gamma=0.1, beta=1.0, iw=True, seed=67, lr_grid=LR_GRID, exp3_feedback = "played", **nb1_kwargs):
        grid = list((h, lr) for h in H_GRID for lr in lr_grid)
        self.K = K
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.models = [NB1(K=K, H=h, D=D, lr=lr, gamma=gamma, seed=seed, iw=iw, **nb1_kwargs) for h, lr in grid]
        self.exp3s = [EXP3(len(self.models), gamma=exp3_gamma, beta=beta, seed=seed+k) for k in range(K)]
        self.exp3_feedback = exp3_feedback

    def select(self, x_idx):
        for model in self.models:
            model.predict(x_idx)
        self.chosen = [exp3.draw() for exp3 in self.exp3s]
        scores = np.array([self.models[m].y[k] for k, m in enumerate(self.chosen)])
        greedy_idx = int(scores.argmax())
        arm = greedy_idx
        if self.rng.random() < self.gamma:
            arm = self.rng.integers(self.K)
        self.propensity = self.gamma / self.K + (1 - self.gamma) * (arm == greedy_idx)
        return arm

    def update(self, arm, reward):
        for model in self.models:
            model.update(arm, reward)
        if self.exp3_feedback == "played":
            self.exp3s[arm].update(reward)
        else:
            for e in self.exp3s:
                e.update(reward)