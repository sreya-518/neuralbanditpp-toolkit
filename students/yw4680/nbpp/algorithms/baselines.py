"""Baselines: linear bandits (LinUCB, linear Thompson sampling), Banditron,
Neural Thompson sampling, and the non-learning routers."""
from __future__ import annotations

import numpy as np


def _dense(x, d, sparse):
    """Context as a dense vector with a trailing bias feature."""
    v = np.zeros(d + 1)
    if sparse:
        v[x] = 1.0
    else:
        v[:d] = x
    v[d] = 1.0
    return v


class LinUCB:
    """Disjoint LinUCB (Li et al., 2010) with Sherman-Morrison updates."""
    name = "LinUCB"

    def __init__(self, d, n_arms, alpha=0.25, reg=1.0, sparse=False, seed=0):
        self.d, self.sparse, self.alpha, self.reg = d, sparse, alpha, reg
        self.rng = np.random.default_rng(seed)
        p = d + 1
        self.Ainv = np.zeros((0, p, p))
        self.b = np.zeros((0, p))
        self.theta = np.zeros((0, p))
        for _ in range(n_arms):
            self.add_arm()

    @property
    def n_arms(self):
        return len(self.b)

    def add_arm(self):
        p = self.d + 1
        self.Ainv = np.concatenate([self.Ainv, np.eye(p)[None] / self.reg])
        self.b = np.vstack([self.b, np.zeros(p)])
        self.theta = np.vstack([self.theta, np.zeros(p)])

    def _scores(self, mean, var):
        return mean + self.alpha * np.sqrt(var)

    def select(self, x):
        v = _dense(x, self.d, self.sparse)
        Av = self.Ainv @ v                                   # (K, p)
        mean = self.theta @ v
        var = np.maximum(Av @ v, 0.0)
        s = self._scores(mean, var)
        self._v, self._Av = v, Av
        return int(np.argmax(s + 1e-12 * self.rng.random(len(s))))

    def update(self, x, k, r):
        v, Av = self._v, self._Av[k]
        self.Ainv[k] -= np.outer(Av, Av) / (1.0 + v @ Av)
        self.b[k] += r * v
        self.theta[k] = self.Ainv[k] @ self.b[k]


class LinTS(LinUCB):
    """Linear Thompson sampling / Contextual Thompson Sampling (Agrawal &
    Goyal, 2013).  The score x'theta~ with theta~ ~ N(theta, v^2 A^-1) is
    sampled directly as N(x'theta, v^2 x'A^-1 x), which has the same law."""
    name = "LinTS (CTS)"

    def __init__(self, d, n_arms, v=0.25, reg=1.0, sparse=False, seed=0):
        super().__init__(d, n_arms, alpha=v, reg=reg, sparse=sparse, seed=seed)

    def _scores(self, mean, var):
        return mean + self.alpha * np.sqrt(var) * self.rng.standard_normal(len(mean))


class Banditron:
    """Banditron (Kakade et al., 2008) for multiclass bandit feedback."""
    name = "Banditron"

    def __init__(self, d, n_arms, gamma=0.01, sparse=False, seed=0):
        self.d, self.sparse, self.gamma = d, sparse, gamma
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((n_arms, d + 1))

    @property
    def n_arms(self):
        return len(self.W)

    def select(self, x):
        v = _dense(x, self.d, self.sparse)
        s = self.W @ v
        yhat = int(np.argmax(s + 1e-12 * self.rng.random(len(s))))
        k = int(self.rng.integers(self.n_arms)) if self.rng.random() < self.gamma else yhat
        self._v, self._yhat = v, yhat
        self._prob = self.gamma / self.n_arms + (1.0 - self.gamma) * (k == yhat)
        return k

    def update(self, x, k, r):
        self.W[self._yhat] -= self._v
        if r > 0:
            self.W[k] += (r / self._prob) * self._v


class NeuralTS:
    """Neural Thompson sampling (Zhang et al., 2021) with one ReLU network per
    arm, a diagonal approximation of the design matrix and online SGD."""
    name = "NeuralTS"

    def __init__(self, d, n_arms, hidden=50, lr=0.05, nu=0.1, reg=1.0,
                 sparse=False, x_sq_norm=12.0, seed=0):
        self.d, self.m, self.sparse = d, hidden, sparse
        self.lr, self.nu, self.reg, self.x_sq_norm = lr, nu, reg, x_sq_norm
        self.rng = np.random.default_rng(seed)
        self.W1 = np.zeros((0, d, hidden))
        self.b1 = np.zeros((0, hidden))
        self.W2 = np.zeros((0, hidden))
        self.b2 = np.zeros(0)
        self.U1 = np.zeros((0, d, hidden))
        self.Ub1 = np.zeros((0, hidden))
        self.U2 = np.zeros((0, hidden))
        self.Ub2 = np.zeros(0)
        for _ in range(n_arms):
            self.add_arm()

    @property
    def n_arms(self):
        return len(self.b2)

    def add_arm(self):
        d, m, rng = self.d, self.m, self.rng
        cat = lambda a, b: np.concatenate([a, b[None]])
        self.W1 = cat(self.W1, rng.normal(0, np.sqrt(2.0 / self.x_sq_norm), (d, m)))
        self.b1 = cat(self.b1, np.zeros(m))
        self.W2 = cat(self.W2, rng.normal(0, np.sqrt(1.0 / m), m))
        self.b2 = np.append(self.b2, 0.0)
        self.U1 = cat(self.U1, np.full((d, m), self.reg))
        self.Ub1 = cat(self.Ub1, np.full(m, self.reg))
        self.U2 = cat(self.U2, np.full(m, self.reg))
        self.Ub2 = np.append(self.Ub2, self.reg)

    def _x(self, x):
        if self.sparse:
            v = np.zeros(self.d)
            v[x] = 1.0
            return v
        return x

    def select(self, x):
        v = self._x(x)
        a = np.einsum("d,kdm->km", v, self.W1) + self.b1
        h = np.maximum(a, 0.0)
        f = (h * self.W2).sum(axis=1) + self.b2
        da = self.W2 * (a > 0)                               # df/da, (K, m)
        var = (np.einsum("d,km,kdm->k", v * v, da * da, 1.0 / self.U1)
               + (da * da / self.Ub1).sum(1) + (h * h / self.U2).sum(1) + 1.0 / self.Ub2)
        s = f + self.nu * np.sqrt(self.reg * var) * self.rng.standard_normal(len(f))
        self._v, self._h, self._f, self._da = v, h, f, da
        return int(np.argmax(s))

    def update(self, x, k, r):
        v, h, da = self._v, self._h[k], self._da[k]
        gW1 = np.outer(v, da)
        self.U1[k] += gW1 * gW1
        self.Ub1[k] += da * da
        self.U2[k] += h * h
        self.Ub2[k] += 1.0
        err = np.clip(self._f[k] - r, -1.0, 1.0)            # keeps SGD stable
        self.W1[k] -= self.lr * err * gW1
        self.b1[k] -= self.lr * err * da
        self.W2[k] -= self.lr * err * h
        self.b2[k] -= self.lr * err


class RandomPolicy:
    name = "Random"

    def __init__(self, d, n_arms, seed=0, **_):
        self.rng = np.random.default_rng(seed)
        self.K = n_arms

    @property
    def n_arms(self):
        return self.K

    def add_arm(self):
        self.K += 1

    def select(self, x):
        return int(self.rng.integers(self.K))

    def update(self, x, k, r):
        pass


class FixedArm:
    """Always route to the same arm (e.g. always GPT-4)."""

    def __init__(self, arm, name=None):
        self.arm, self.name = arm, name or f"Fixed[{arm}]"

    def add_arm(self):
        pass

    def select(self, x):
        return self.arm

    def update(self, x, k, r):
        pass


class KNNRouter:
    """Supervised router trained offline with full information.

    For each arm it predicts quality and cost of a prompt as the average over
    the ``k`` most similar prompts of a labelled offline split (cosine
    similarity), then routes to the arm with the highest predicted utility.
    It never learns online.  ``price_aware`` routers are told the current
    price multipliers (public price lists); static ones keep the prices seen
    in training.  Arms added after training cannot be routed to, since no
    labelled data exists for them.
    """

    def __init__(self, X_train, Q_train, C_train, lam, c_max, k=25, price_aware=False,
                 name=None):
        self.X = X_train / np.linalg.norm(X_train, axis=1, keepdims=True)
        self.Q, self.C = Q_train, C_train
        self.lam, self.c_max, self.k = lam, c_max, k
        self.n_trained = Q_train.shape[1]
        self.price_aware = price_aware
        self.price = np.ones(self.n_trained)
        self.name = name or ("kNN router (price-aware)" if price_aware else "kNN router")

    def add_arm(self):
        pass

    def set_prices(self, multipliers):
        if self.price_aware:
            self.price = np.asarray(multipliers[:self.n_trained], dtype=float)

    def select(self, x):
        sims = self.X @ (x / np.linalg.norm(x))
        nn = np.argpartition(-sims, self.k)[:self.k]
        q = self.Q[nn].mean(axis=0)
        c = np.minimum(self.C[nn] * self.price, self.c_max).mean(axis=0)
        return int(np.argmax(q - self.lam * c))

    def update(self, x, k, r):
        pass
