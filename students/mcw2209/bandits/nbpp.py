"""NeuralBandit++ network bank: MLPBank with modern training toggles.

Same layout as `MLPBank` (M models x K arms, hidden units of all models laid out
end to end, sparse inputs), plus:

  optimizer     sgd | adam | adamw            (+ weight_decay; betas, eps)
  lr_schedule   none | cosine | inverse_sqrt  (on the global update count)
  norm          none | layernorm              (per network, over its own hidden units)
  dropout       float in [0, 1)               (on hidden activations, training only)
  activation    sigmoid | relu | gelu         (hidden layer; output stays sigmoid)

Loss is 0.5 * scale * (out - r)^2, where `scale` is the importance weight. With
the defaults (sgd, none, none, 0.0, sigmoid) it reproduces MLPBank exactly.

Optimizer state is per network: only the played arm's networks receive a
gradient, so only they take a step. That's equivalent to one optimizer per network.
Adam is dense over the played arm's parameters: rows of W1 for inactive inputs
still decay their moments and move.

Weight decay applies to W1 and W2 only, not to biases or LayerNorm gain/shift.
LayerNorm on a 1-unit network would output a constant, so it is skipped
(identity) for hidden size 1.
"""

from __future__ import annotations

import math

import numpy as np

from .mlp_bank import sigmoid

GELU_C = math.sqrt(2.0 / math.pi)


def _sig(z):
    return sigmoid(z)


def _dsig(z, a):
    return a * (1.0 - a)


def _relu(z):
    return np.maximum(z, 0.0)


def _drelu(z, a):
    return (z > 0).astype(np.float64)


def _gelu(z):  # tanh approximation
    return 0.5 * z * (1.0 + np.tanh(GELU_C * (z + 0.044715 * z * z * z)))


def _dgelu(z, a):
    t = np.tanh(GELU_C * (z + 0.044715 * z * z * z))
    return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * GELU_C * (1.0 + 3 * 0.044715 * z * z)


ACTIVATIONS = {"sigmoid": (_sig, _dsig), "relu": (_relu, _drelu), "gelu": (_gelu, _dgelu)}


def activation_fns(name: str):
    """(f, df) for a hidden activation; df takes (z, f(z)). Module-level, so banks pickle."""
    if name not in ACTIVATIONS:
        raise ValueError(f"unknown activation {name!r}")
    return ACTIVATIONS[name]


def lr_factor(schedule: str, t: int, horizon: int | None, tau: float) -> float:
    """Multiplier on the base learning rate at global update t (0-based)."""
    if schedule == "none":
        return 1.0
    if schedule == "cosine":
        if not horizon:
            raise ValueError("cosine schedule needs schedule_horizon")
        return 0.5 * (1.0 + math.cos(math.pi * min(t, horizon) / horizon))
    if schedule == "inverse_sqrt":
        return 1.0 / math.sqrt(1.0 + t / tau)
    raise ValueError(f"unknown lr_schedule {schedule!r}")


class PPBank:
    PARAMS = ("W1", "W2", "b1", "b2", "g", "beta")

    def __init__(
        self,
        n_features: int,
        n_arms: int,
        hidden_sizes: list[int],
        lrs: list[float],
        rng: np.random.Generator,
        init_scale: float = 0.5,
        bias: bool = False,
        optimizer: str = "sgd",
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        adam_mode: str = "dense",
        lr_schedule: str = "none",
        schedule_horizon: int | None = None,
        schedule_tau: float = 10_000.0,
        norm: str = "none",
        ln_eps: float = 1e-5,
        dropout: float = 0.0,
        activation: str = "sigmoid",
    ):
        if optimizer not in ("sgd", "adam", "adamw"):
            raise ValueError(f"unknown optimizer {optimizer!r}")
        if adam_mode not in ("dense", "lazy"):
            raise ValueError("adam_mode must be 'dense' or 'lazy'")
        if norm not in ("none", "layernorm"):
            raise ValueError(f"unknown norm {norm!r} (BatchNorm is not supported at batch size 1)")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        lr_factor(lr_schedule, 0, schedule_horizon, schedule_tau)  # validate early

        self.D, self.K, self.M = n_features, n_arms, len(hidden_sizes)
        self.hidden_sizes = np.asarray(hidden_sizes, dtype=np.int64)
        self.lrs = np.asarray(lrs, dtype=np.float64)
        self.seg = np.repeat(np.arange(self.M), self.hidden_sizes)
        self.starts = np.concatenate([[0], np.cumsum(self.hidden_sizes)[:-1]])
        self.H = int(self.hidden_sizes.sum())
        self.rng = rng
        self.bias = bias
        self.optimizer, self.weight_decay = optimizer, weight_decay
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.adam_mode = adam_mode
        self.lr_schedule, self.schedule_horizon, self.schedule_tau = lr_schedule, schedule_horizon, schedule_tau
        self.layernorm = norm == "layernorm"
        self.ln_eps = ln_eps
        self.dropout = dropout
        self.act, self.dact = activation_fns(activation)

        # Same RNG consumption order as MLPBank, so the defaults give identical init.
        u = lambda *s: rng.uniform(-init_scale, init_scale, size=s)
        self.W1 = u(self.K, self.H, self.D)
        self.W2 = u(self.K, self.H)
        self.b1 = u(self.K, self.H) if bias else np.zeros((self.K, self.H))
        self.b2 = u(self.K, self.M) if bias else np.zeros((self.K, self.M))
        self.g = np.ones((self.K, self.H))
        self.beta = np.zeros((self.K, self.H))
        self.trainable = ["W1", "W2"] + (["b1", "b2"] if bias else []) + (["g", "beta"] if self.layernorm else [])

        # LayerNorm applies to models with >= 2 hidden units
        self.ln_on = (self.hidden_sizes >= 2)[self.seg]  # (H,)
        self.seg_size = self.hidden_sizes[self.seg].astype(np.float64)  # (H,)

        if optimizer in ("adam", "adamw"):
            self.m = {n: np.zeros_like(getattr(self, n)) for n in self.trainable}
            self.v = {n: np.zeros_like(getattr(self, n)) for n in self.trainable}
        self.arm_steps = np.zeros(self.K, dtype=np.int64)
        self.t = 0  # global number of updates (for schedules)
        self._x = None

    # ---------------------------------------------------------------- pieces
    def _segmean(self, a: np.ndarray) -> np.ndarray:
        """Per-model mean over hidden units, broadcast back to (..., H)."""
        s = np.add.reduceat(a, self.starts, axis=-1)
        return s[..., self.seg] / self.seg_size

    def _hidden(self, a: np.ndarray, g: np.ndarray, beta: np.ndarray):
        """Pre-activation a (..., H) -> (z, h, n, inv_std). g/beta: LayerNorm gain/shift."""
        if not self.layernorm:
            z = a
            n = inv = None
        else:
            mu = self._segmean(a)
            c = a - mu
            var = self._segmean(c * c)
            inv = 1.0 / np.sqrt(var + self.ln_eps)
            n = np.where(self.ln_on, c * inv, a)
            z = np.where(self.ln_on, n * g + beta, a)
        return z, self.act(z), n, inv

    # ---------------------------------------------------------------- forward
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Eval-mode outputs (no dropout) for every (model, arm): shape (M, K)."""
        nz = np.flatnonzero(x)
        xv = x[nz].astype(np.float64)
        a = self.W1[:, :, nz] @ xv + self.b1  # (K, H)
        _, h, _, _ = self._hidden(a, self.g, self.beta)
        out = sigmoid(np.add.reduceat(self.W2 * h, self.starts, axis=1) + self.b2)
        self._x, self._nz, self._xv = x, nz, xv
        return out.T

    # ----------------------------------------------------------------- update
    def update(self, x: np.ndarray, arm: int, reward: float, scale) -> None:
        if self._x is not x:
            self.forward(x)
        k, nz, xv = arm, self._nz, self._xv
        scale = np.broadcast_to(np.asarray(scale, dtype=np.float64), (self.M,))

        # training-mode forward for the played arm (with dropout)
        a = self.W1[k][:, nz] @ xv + self.b1[k]
        z, h, n, inv = self._hidden(a, self.g[k], self.beta[k])
        if self.dropout > 0:
            mask = (self.rng.random(self.H) >= self.dropout) / (1.0 - self.dropout)
        else:
            mask = None
        hd = h * mask if mask is not None else h
        out = sigmoid(np.add.reduceat(self.W2[k] * hd, self.starts) + self.b2[k])

        # backward; loss_m = 0.5 * scale_m * (out_m - r)^2
        d2 = scale * (out - reward) * out * (1.0 - out)  # (M,)
        d2h = d2[self.seg]
        grads = {"W2": d2h * hd, "b2": d2}
        dh = d2h * self.W2[k]
        if mask is not None:
            dh = dh * mask
        dz = dh * self.dact(z, h)
        if self.layernorm:
            grads["g"] = np.where(self.ln_on, dz * n, 0.0)
            grads["beta"] = np.where(self.ln_on, dz, 0.0)
            dn = dz * self.g[k]
            da_ln = inv * (dn - self._segmean(dn) - n * self._segmean(dn * n))
            da = np.where(self.ln_on, da_ln, dz)
        else:
            da = dz
        grads["b1"] = da
        grads["W1_nz"] = np.outer(da, xv)  # gradient on active input columns only

        self._step(k, nz, grads)
        self._x = None

    # -------------------------------------------------------------- optimizer
    def _step(self, k: int, nz: np.ndarray, grads: dict) -> None:
        f = lr_factor(self.lr_schedule, self.t, self.schedule_horizon, self.schedule_tau)
        self.t += 1
        self.arm_steps[k] += 1
        lr_h = self.lrs[self.seg] * f  # (H,)
        lr_m = self.lrs * f  # (M,)
        lr_of = {"W1": lr_h[:, None], "W2": lr_h, "b1": lr_h, "b2": lr_m, "g": lr_h, "beta": lr_h}
        wd = self.weight_decay
        decayed = ("W1", "W2")

        if self.optimizer == "sgd":
            for name in self.trainable:
                P = getattr(self, name)[k]
                if name == "W1":
                    if wd:
                        P -= lr_of["W1"] * wd * P  # L2 on all of W1[k]
                    P[:, nz] -= lr_of["W1"] * grads["W1_nz"]
                else:
                    g = grads[name] + (wd * P if name in decayed and wd else 0.0)
                    P -= lr_of[name] * g
            return

        # Adam / AdamW (per-network step count for bias correction)
        tk = self.arm_steps[k]
        b1, b2 = self.beta1, self.beta2
        c1, c2 = 1.0 - b1**tk, 1.0 - b2**tk
        coupled = self.optimizer == "adam" and wd > 0
        for name in self.trainable:
            P = getattr(self, name)[k]
            if name == "W1" and not coupled:
                self._adam_W1(k, nz, grads["W1_nz"], lr_h, c1, c2, wd)
                continue
            if name == "W1":  # coupled L2 (added below) makes the gradient dense
                g = np.zeros_like(P)
                g[:, nz] = grads["W1_nz"]
                if self.adam_mode == "lazy":
                    raise ValueError("adam_mode='lazy' is not supported with coupled L2 (use adamw)")
            else:
                g = grads[name]
            if self.optimizer == "adam" and wd and name in decayed:
                g = g + wd * P  # coupled L2
            m, v = self.m[name][k], self.v[name][k]
            m *= b1
            m += (1.0 - b1) * g
            v *= b2
            v += (1.0 - b2) * g * g
            if self.optimizer == "adamw" and wd and name in decayed:
                P -= lr_of[name] * wd * P  # decoupled
            P -= lr_of[name] * (m / c1) / (np.sqrt(v / c2) + self.eps)

    def _adam_W1(self, k, nz, gnz, lr_h, c1, c2, wd):
        """Adam/AdamW step on W1[k], whose gradient is nonzero only in columns `nz`.

        dense: exact Adam. Every column's moments decay and every column moves.
        lazy:  only the active columns are touched (like LazyAdam / SparseAdam),
               including AdamW's decay.
        """
        b1, b2, eps = self.beta1, self.beta2, self.eps
        P, m, v = self.W1[k], self.m["W1"][k], self.v["W1"][k]
        lr = lr_h[:, None]
        decoupled = self.optimizer == "adamw" and wd > 0
        if self.adam_mode == "lazy":
            mz = b1 * m[:, nz] + (1.0 - b1) * gnz
            vz = b2 * v[:, nz] + (1.0 - b2) * gnz * gnz
            m[:, nz] = mz
            v[:, nz] = vz
            Pz = P[:, nz]
            if decoupled:
                Pz *= 1.0 - lr * wd
            Pz -= (lr / c1) * mz / (np.sqrt(vz / c2) + eps)
            P[:, nz] = Pz
            return
        m *= b1
        m[:, nz] += (1.0 - b1) * gnz
        v *= b2
        v[:, nz] += (1.0 - b2) * gnz * gnz
        if decoupled:
            P *= 1.0 - lr * wd
        # (m/c1) / (sqrt(v/c2) + eps) == sqrt(c2)/c1 * m / (sqrt(v) + eps*sqrt(c2))
        sc2 = math.sqrt(c2)
        denom = np.sqrt(v)
        denom += eps * sc2
        np.divide(m, denom, out=denom)
        denom *= lr * (sc2 / c1)
        P -= denom

    def loss(self, x: np.ndarray, rewards: np.ndarray) -> np.ndarray:
        """Eval-mode 0.5 (out - r_k)^2 for every (model, arm). Test helper."""
        return 0.5 * (self.forward(x) - rewards[None, :]) ** 2


def make_bank(n_features, n_arms, hidden_sizes, lrs, rng, init_scale=0.5, bias=False, net=None):
    """Original MLPBank if `net` is empty/None, otherwise a PPBank with those options."""
    net = dict(net or {})
    net.pop("backend", None)
    if not net:
        from .mlp_bank import MLPBank

        return MLPBank(n_features, n_arms, hidden_sizes, lrs, rng, init_scale, bias)
    return PPBank(n_features, n_arms, hidden_sizes, lrs, rng, init_scale, bias, **net)
