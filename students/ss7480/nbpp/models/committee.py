"""the k x m committee as one set of tensors: m models (hidden size, learning rate) per action.

each network is the paper's: one hidden layer of sigmoid units, sigmoid output, quadratic loss.
hidden layers of different sizes are padded to the largest and masked, so every model for an
action is evaluated and updated in one batched operation.
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class Committee:
    def __init__(self, n_features, n_actions, hidden, lrs, rng):
        self.D, self.K, self.M, self.H = n_features, n_actions, len(hidden), max(hidden)
        self.hidden = np.asarray(hidden)
        self.lrs = np.asarray(lrs, dtype=np.float64)
        self.mask = (np.arange(self.H)[None, :] < self.hidden[:, None]).astype(np.float64)  # (M, H)
        self.rng = rng
        M, K, H, D = self.M, self.K, self.H, self.D
        self.W1, self.b1 = np.empty((M, K, H, D)), np.empty((M, K, H))
        self.W2, self.b2 = np.empty((M, K, H)), np.empty((M, K))
        for m in range(M):
            for k in range(K):
                self.init_net(m, k)

    def init_net(self, m, k) -> None:
        """paper's init: uniform in (-0.5, 0.5). biases are our choice, the paper does not say."""
        u = lambda *s: self.rng.uniform(-0.5, 0.5, size=s)
        self.W1[m, k], self.b1[m, k] = u(self.H, self.D), u(self.H)
        self.W2[m, k], self.b2[m, k] = u(self.H) * self.mask[m], u()

    def score_drawn(self, nz, vals, drawn) -> np.ndarray:
        """output of the one drawn model per action: (K,)."""
        ks = np.arange(self.K)
        h = sigmoid(self.W1[drawn, ks][:, :, nz] @ vals + self.b1[drawn, ks])
        return sigmoid((self.W2[drawn, ks] * h).sum(axis=1) + self.b2[drawn, ks])

    def update_action(self, nz, vals, a, reward, inv_p) -> None:
        """one importance-weighted sgd step on every model's network for the played action."""
        W1a = self.W1[:, a]  # (M, H, D) view, edits land in place
        h = sigmoid(W1a[:, :, nz] @ vals + self.b1[:, a])
        o = sigmoid((self.W2[:, a] * h).sum(axis=1) + self.b2[:, a])
        d_out = (reward - o) * o * (1 - o)
        d_hid = d_out[:, None] * self.W2[:, a] * h * (1 - h)
        step = self.lrs * inv_p
        self.W2[:, a] += (step * d_out)[:, None] * h * self.mask
        self.b2[:, a] += step * d_out
        g = step[:, None] * d_hid
        W1a[:, :, nz] += g[:, :, None] * vals
        self.b1[:, a] += g

    def n_params(self) -> int:
        return int(self.K * np.sum(self.hidden * (self.D + 2) + 1))
