"""Neural UCB and Neural Thompson Sampling with a diagonal Z.

Baselines from Zhou, Li & Gu (ICML 2020) and Zhang et al. (ICLR 2021), adapted to
NeuralBandit1's network so the comparison isolates the exploration method:
  - one NB1 network per class (sigmoid, no biases, uniform(-0.5, 0.5) init)
  - online SGD, one step per round (no replay retraining)
  - rule E: the played class's network trains on every play with step = lr
  - gamma = 0: no random exploration; the bonus does the exploring

For each class a, with h = sigmoid(W1[a] x) and o = sigmoid(W2[a] . h):
  g = d o / d theta_a                          (gradient of the OUTPUT, not the loss)
    dW2 = o(1 - o) h
    dW1 = outer(o(1 - o) W2[a] h(1 - h), x)
  Z_a = lambda (diagonal), Z_a += g^2 each time a is played
  bonus_a = nu * sqrt(sum(g^2 / Z_a))
  Neural UCB plays argmax(o_a + bonus_a)
  Neural TS  plays argmax(o_a + bonus_a * z_a), z_a ~ N(0, 1)
The paper's 1/m scaling is folded into nu.

Check: nu = 0 reproduces NeuralBandit1 with gamma = 0 exactly (same seed).
bandit.py is not changed.
"""
import numpy as np
from .bandit import NeuralBandit1


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class NeuralUCB(NeuralBandit1):
    def __init__(self, n_actions, n_features, n_hidden, lr, nu=0.1, lam=1.0,
                 mode="ucb", seed=0):
        assert mode in ("ucb", "ts")
        super().__init__(n_actions, n_features, n_hidden, lr, gamma=0.0, seed=seed)
        self.nu, self.lam, self.mode = nu, lam, mode
        # Inverse of the diagonal Z, stored directly (one entry per weight).
        self.invZ1 = np.full(self.W1.shape, 1.0 / lam)   # (K, C, D)
        self.invZ2 = np.full(self.W2.shape, 1.0 / lam)   # (K, C)
        self.rng_ts = np.random.default_rng(seed + 1)     # own stream for TS noise
        self.n_steps = 0
        self.bonus_sum = np.zeros(n_actions)              # logging: mean bonus per class
        self.play_count = np.zeros(n_actions)

    def _features(self, x):
        """Outputs and output-gradient pieces for all classes at once."""
        H = sigmoid(self.W1 @ x)                          # (K, C)
        O = sigmoid((self.W2 * H).sum(axis=1))            # (K,)
        s = O * (1 - O)                                   # (K,)
        g2 = s[:, None] * H                               # dO/dW2, (K, C)
        dh = s[:, None] * self.W2 * H * (1 - H)           # dO/dW1 = outer(dh, x), (K, C)
        return H, O, g2, dh

    def bonus(self, x, g2, dh):
        # sum over W1 entries of (dh_c * x_d)^2 / Z1 + sum over W2 entries of g2_c^2 / Z2
        q1 = np.einsum("kc,kcd,d->k", dh ** 2, self.invZ1, x * x)
        q2 = (g2 ** 2 * self.invZ2).sum(axis=1)
        return self.nu * np.sqrt(q1 + q2)

    def choose(self, x):
        x = x.astype(float)
        H, O, g2, dh = self._features(x)
        b = self.bonus(x, g2, dh)
        if self.mode == "ucb":
            score = O + b
        else:
            score = O + b * self.rng_ts.standard_normal(self.n_actions)
        action = int(np.argmax(score))
        self._cache = (x, H, O, g2, dh)
        self.bonus_sum += b
        self.n_steps += 1
        return action

    def update(self, x, action, reward):
        x, H, O, g2, dh = self._cache
        a = action
        # Z update with the gradient at decision time (as in Algorithm 1)
        self.invZ1[a] = 1.0 / (1.0 / self.invZ1[a] + np.outer(dh[a] ** 2, x * x))
        self.invZ2[a] = 1.0 / (1.0 / self.invZ2[a] + g2[a] ** 2)
        self.play_count[a] += 1
        # Rule E: train the played class's network on every play, step = lr.
        # Uses NB1's own train() with p = 1, so the update is bit-for-bit NB1's.
        self.train(x, a, reward, 1.0)

    def stats(self):
        """Mean bonus per class over the run, and the share of plays per class."""
        return (self.bonus_sum / max(self.n_steps, 1),
                self.play_count / max(self.play_count.sum(), 1))
