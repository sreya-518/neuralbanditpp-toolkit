"""NeuralBandit++ -- the proposed extension of NeuralBandit3.

Each arm owns a committee of H hyper-parameter configurations x B bootstrap
replicas (H=5, B=3: the same 15 networks per arm as the original committee).
Changes with respect to NeuralBandit3:

1. No importance weights.  The original update divides by the propensity of
   the played arm, i.e. multiplies SGD steps by up to K / gamma (1,400 on
   Forest Cover, 2,200 on RouterBench), which saturates the sigmoid units.
   Each network is instead fitted to the rewards of its own arm, as a
   regression model (the committee mean is a bagged estimate).
2. Exploration from the committee's disagreement.  Each arm is scored by
   mean + tau * (sample - mean), where ``sample`` is one replica drawn
   uniformly (tau = 1 is plain bootstrapped Thompson sampling, tau = 0 is
   greedy on the bagged mean).  New arms start optimistic.
3. Online bootstrap with sliding-window replay.  Every replica weights every
   observation by its own Poisson(1) draw (Oza & Russell, 2001); the last
   ``window`` observations of each arm are kept with these weights and a
   minibatch of ``replay`` of them is replayed after each online step.  The
   window bounds how long stale data survive a drift.
4. Discounted EXP3.  The per-arm configuration selector forgets evidence
   older than ~1 / (1 - discount) rounds.

A small uniform floor ``gamma`` keeps every arm reachable.
"""
from __future__ import annotations

import numpy as np

from ..exploration.exp3 import Exp3Bank
from ..models.committee import MLPCommittee

# Cross-shaped subset of the paper grid centred on its median model.
CROSS_GRID = [(25, 0.1), (50, 0.1), (100, 0.1), (50, 0.01), (50, 1.0)]


class NeuralBanditPP:
    name = "NeuralBandit++"

    def __init__(self, d, n_arms, grid=CROSS_GRID, n_boot=3, gamma=0.005,
                 gamma_model=0.1, discount=0.9999, explore="ts", scale=0.25,
                 thompson=True, bootstrap=True, replay=8, window=2000,
                 optimistic=0.85, sparse=False, loss="mse", seed=0):
        self.rng = np.random.default_rng(seed)
        self.d, self.sparse = d, sparse
        self.H, self.B = len(grid), n_boot
        self.gamma, self.bootstrap = gamma, bootstrap
        self.explore = explore if thompson else "greedy"
        self.scale = scale
        self.replay, self.window, self.optimistic = replay, window, optimistic
        hs, lrs = zip(*grid)
        # member j = configuration j // B, replica j % B
        self.net = MLPCommittee(d, n_arms, np.repeat(hs, n_boot), np.repeat(lrs, n_boot),
                                self.rng, sparse=sparse, loss=loss)
        self.exp3 = Exp3Bank(n_arms, self.H, gamma_model, self.rng, discount)
        self._bufX, self._bufy, self._bufw, self._n = [], [], [], []
        for _ in range(n_arms):
            self._add_buffer()

    @property
    def n_arms(self):
        return self.net.K

    def _add_buffer(self):
        self._bufX.append(None)          # allocated on first insert (context shape)
        self._bufy.append(np.zeros(self.window))
        self._bufw.append(np.zeros((self.window, self.net.M)))
        self._n.append(0)

    def add_arm(self):
        self.net.add_arm(optimistic=self.optimistic)
        self.exp3.add_row()
        self._add_buffer()

    def select(self, x):
        K = self.n_arms
        out = self.net.forward(x).reshape(K, self.H, self.B)
        cfg = self.exp3.draw()
        reps = out[np.arange(K), cfg]                        # (K, B) replicas
        mean = reps.mean(axis=1)
        if self.explore == "ts":        # tempered bootstrapped Thompson sampling
            sample = reps[np.arange(K), self.rng.integers(self.B, size=K)]
            scores = mean + self.scale * (sample - mean)
        elif self.explore == "ucb":     # optimism in the replicas' spread
            scores = mean + self.scale * reps.std(axis=1)
        else:
            scores = mean
        greedy = int(np.argmax(scores + 1e-12 * self.rng.random(K)))
        self._cfg = cfg
        if self.rng.random() < self.gamma:
            return int(self.rng.integers(K))
        return greedy

    def update(self, x, k, r):
        M = self.net.M
        w = self.rng.poisson(1.0, size=M).astype(float) if self.bootstrap else np.ones(M)
        self.net.backward(x, k, r, self.net.lrs * w)
        self.exp3.update(self._cfg, r)
        if not self.replay:
            return
        n = self._n[k]
        if self._bufX[k] is None:
            self._bufX[k] = np.zeros((self.window,) + np.shape(x), dtype=np.asarray(x).dtype)
        slot = n % self.window
        self._bufX[k][slot], self._bufy[k][slot], self._bufw[k][slot] = x, r, w
        self._n[k] = n + 1
        if n + 1 >= self.replay:
            idx = self.rng.integers(min(n + 1, self.window), size=self.replay)
            eta = self.net.lrs[None, :] * self._bufw[k][idx] / self.replay
            self.net.backward_batch(self._bufX[k][idx], k, self._bufy[k][idx], eta)
