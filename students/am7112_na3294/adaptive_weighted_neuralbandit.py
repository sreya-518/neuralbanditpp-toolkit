#!/usr/bin/env python3
"""Adaptive Weighted NeuralBandit (AW-NB)

Executable counterpart of adaptive_weighted_neuralbandit.ipynb.
Preserves the original experimental protocol, hyperparameters, and cache keys.

Examples:
  python adaptive_weighted_neuralbandit.py --smoke
  python adaptive_weighted_neuralbandit.py --scenario S1 --run-tag paper_final_v1
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

LOCAL_PATH = "covtype.data.gz"
GAMMA, GAMMA_MODEL = 0.005, 0.1
N_JOBS = -1


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_covertype(local_path: str = LOCAL_PATH):
    try:
        from ucimlrepo import fetch_ucirepo

        covertype = fetch_ucirepo(id=31)
        X = covertype.data.features
        y = covertype.data.targets
        print(covertype.metadata)
        print(covertype.variables)
        y = y.iloc[:, 0]
    except Exception as e:
        print(f"ucimlrepo failed ({type(e).__name__}); loading {local_path}")
        df = pd.read_csv(local_path, header=None)
        X, y = df.iloc[:, :54], df.iloc[:, 54]

    print(X.shape)
    print(y.value_counts().sort_index())
    return X, y


def to_binary_features(X, n_bins=5):
    """Paper: each continuous variable -> 5 equal-frequency bins (one-hot); keep the 44 binary columns.
    Ranking first guarantees exactly 5 bins even for columns with many ties."""
    X = X.reset_index(drop=True)
    cont = X.iloc[:, :10]
    binary = X.iloc[:, 10:54].to_numpy(dtype=np.int8)
    blocks = []
    for col in cont.columns:
        bins = pd.qcut(cont[col].rank(method="first"), n_bins, labels=False).to_numpy()
        blocks.append(np.eye(n_bins, dtype=np.int8)[bins])
    return np.hstack(blocks + [binary])


class CovertypeStream:
    """Plays the shuffled dataset in a loop from a random start.
    drift_every: if set, labels rotate (1->2, ..., 7->1) every drift_every steps (paper: 500,000)."""

    def __init__(self, active, y, start, drift_every=None):
        self.active = active
        self.y = y
        self.n, self.start, self.drift_every = len(self.y), start, drift_every

    def step(self, t):
        i = (self.start + t) % self.n
        label = self.y[i]
        if self.drift_every:
            label = (label + t // self.drift_every) % 7
        return self.active[i], label


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class MLPCommittee:
    """M models x K actions of one-hidden-layer MLPs (sigmoid hidden + sigmoid output, squared error,
    no biases, init in (-0.5, 0.5)), as in NeuralBandit1."""

    def __init__(self, hidden_sizes, lrs, K, D, rng, max_iw=10.0):
        self.M, self.K, H = len(hidden_sizes), K, max(hidden_sizes)
        self.mask = np.zeros((self.M, H))
        for m, c in enumerate(hidden_sizes):
            self.mask[m, :c] = 1.0
        self.W1 = rng.uniform(-0.5, 0.5, (self.M, K, D, H)) * self.mask[:, None, None, :]
        self.W2 = rng.uniform(-0.5, 0.5, (self.M, K, H)) * self.mask[:, None, :]
        self.lr = np.asarray(lrs, dtype=float)
        self.max_iw = max_iw

    def forward(self, active):
        self.h = sigmoid(self.W1[:, :, active, :].sum(axis=2)) * self.mask[:, None, :]
        self.out = sigmoid((self.h * self.W2).sum(-1))
        return self.out

    def update(self, active, k, reward, iw):
        if self.max_iw is not None:
            iw = min(iw, self.max_iw)
        h, o, W2k = self.h[:, k, :], self.out[:, k], self.W2[:, k, :]
        d_out = (o - reward) * o * (1 - o)
        d_h = d_out[:, None] * W2k * h * (1 - h) * self.mask
        step = (self.lr * iw)[:, None]
        self.W2[:, k, :] -= step * d_out[:, None] * h
        W1k = self.W1[:, k]
        W1k[:, active, :] -= (step * d_h)[:, None, :]


def eps_greedy_probs(scores, gamma):
    K = scores.shape[-1]
    P = np.full(scores.shape, gamma / K)
    greedy = scores.argmax(-1)
    np.put_along_axis(P, greedy[..., None], 1 - gamma + gamma / K, axis=-1)
    return P


class EXP3:
    def __init__(self, M, gamma, rng):
        self.logw, self.g, self.M, self.rng = np.zeros(M), gamma, M, rng

    def probs(self):
        w = np.exp(self.logw - self.logw.max())
        return (1 - self.g) * w / w.sum() + self.g / self.M

    def draw(self):
        self.p = self.probs()
        self.m = self.rng.choice(self.M, p=self.p)
        return self.m

    def update(self, reward):
        self.logw[self.m] += self.g * reward / (self.p[self.m] * self.M)


HIDDEN_GRID = [1, 5, 25, 50, 100]
LR_GRID = [0.01, 0.1, 1.0]
GRID = [(c, lr) for c in HIDDEN_GRID for lr in LR_GRID]


class NeuralBandit1:
    def __init__(self, hidden=25, lr=0.1, gamma=0.005, K=7, D=94, seed=0, max_iw=10.0):
        self.rng = np.random.default_rng(seed)
        self.net = MLPCommittee([hidden], [lr], K, D, self.rng, max_iw)
        self.gamma = gamma

    def select(self, active):
        P = eps_greedy_probs(self.net.forward(active)[0], self.gamma)
        k = self.rng.choice(len(P), p=P)
        return k, P[k]

    def update(self, active, k, reward, p_k):
        self.net.update(active, k, reward, 1.0 / p_k)


class NeuralBandit2:
    def __init__(self, gamma=0.005, gamma_model=0.1, K=7, D=94, seed=0, grid=GRID, max_iw=10.0):
        self.rng = np.random.default_rng(seed)
        self.net = MLPCommittee([c for c, _ in grid], [lr for _, lr in grid], K, D, self.rng, max_iw)
        self.exp3 = EXP3(len(grid), gamma_model, self.rng)
        self.gamma = gamma

    def select(self, active):
        P_all = eps_greedy_probs(self.net.forward(active), self.gamma)
        m = self.exp3.draw()
        k = self.rng.choice(P_all.shape[1], p=P_all[m])
        return k, float(self.exp3.p @ P_all[:, k])

    def update(self, active, k, reward, p_k):
        self.net.update(active, k, reward, 1.0 / p_k)
        self.exp3.update(reward)


class NeuralBandit3:
    def __init__(self, gamma=0.005, gamma_model=0.1, K=7, D=94, seed=0, grid=GRID, max_iw=10.0):
        self.rng = np.random.default_rng(seed)
        self.net = MLPCommittee([c for c, _ in grid], [lr for _, lr in grid], K, D, self.rng, max_iw)
        self.exp3 = [EXP3(len(grid), gamma_model, self.rng) for _ in range(K)]
        self.gamma, self.K = gamma, K

    def select(self, active):
        out = self.net.forward(active)
        ms = [e.draw() for e in self.exp3]
        scores = out[ms, np.arange(self.K)]
        P = eps_greedy_probs(scores, self.gamma)
        k = self.rng.choice(self.K, p=P)
        return k, P[k]

    def update(self, active, k, reward, p_k):
        self.net.update(active, k, reward, 1.0 / p_k)
        for e in self.exp3:
            e.update(reward)


class LinUCB:
    def __init__(self, alpha=0.5, K=7, D=94, seed=0):
        self.rng = np.random.default_rng(seed)
        self.Ainv = np.repeat(np.eye(D)[None], K, axis=0)
        self.b = np.zeros((K, D))
        self.alpha, self.D = alpha, D

    def _x(self, active):
        x = np.zeros(self.D)
        x[active] = 1.0
        return x

    def select(self, active):
        x = self._x(active)
        Ax = self.Ainv @ x
        theta = np.einsum("kij,kj->ki", self.Ainv, self.b)
        ucb = theta @ x + self.alpha * np.sqrt(np.maximum(Ax @ x, 0))
        k = self.rng.choice(np.flatnonzero(ucb == ucb.max()))
        return k, 1.0

    def update(self, active, k, reward, p_k):
        x = self._x(active)
        Ax = self.Ainv[k] @ x
        self.Ainv[k] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[k] += reward * x


class Banditron:
    def __init__(self, gamma=0.05, K=7, D=94, seed=0):
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((K, D))
        self.gamma, self.K = gamma, K

    def select(self, active):
        s = self.W[:, active].sum(1)
        self.yhat = self.rng.choice(np.flatnonzero(s == s.max()))
        P = np.full(self.K, self.gamma / self.K)
        P[self.yhat] += 1 - self.gamma
        k = self.rng.choice(self.K, p=P)
        return k, P[k]

    def update(self, active, k, reward, p_k):
        self.W[self.yhat, active] -= 1.0
        if reward:
            self.W[k, active] += 1.0 / p_k


# ---------------------------------------------------------------------------
# Drift detection and reaction
# ---------------------------------------------------------------------------

class PageHinkley:
    def __init__(self, delta, lam, min_samples):
        self.delta, self.lam, self.min_samples = delta, lam, min_samples
        self.reset()

    def reset(self):
        self.n, self.mean, self.m, self.m_min = 0, 0.0, 0.0, 0.0

    def update(self, x):
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.m += self.mean - x - self.delta
        if self.m < self.m_min:
            self.m_min = self.m
        if self.n >= self.min_samples and self.m - self.m_min > self.lam:
            self.reset()
            return True
        return False


class OracleDetector:
    def __init__(self, drift_every):
        self.drift_every, self.t = drift_every, -1

    def update(self, x):
        self.t += 1
        return bool(self.drift_every) and self.t > 0 and self.t % self.drift_every == 0


def detection_stats(alarms, T, drift_every, window):
    points = list(range(drift_every, T, drift_every)) if drift_every else []
    delays, near = [], np.zeros(len(alarms), dtype=bool)
    for d in points:
        hit = (alarms >= d) & (alarms < d + window)
        near |= hit
        delays.append(alarms[hit][0] - d if hit.any() else np.nan)
    return np.array(delays, dtype=float), int((~near).sum())


class DriftMixin:
    def init_drift(self, exp3_reset=False, reset_output=False):
        self.exp3_reset, self.reset_output = exp3_reset, reset_output

    def _exp3s(self):
        e = getattr(self, "exp3", None)
        return [] if e is None else (e if isinstance(e, list) else [e])

    def on_drift(self):
        if self.exp3_reset:
            for e in self._exp3s():
                e.logw[:] = 0.0
        if self.reset_output:
            net = self.net
            net.W2 = self.rng.uniform(-0.5, 0.5, net.W2.shape) * net.mask[:, None, :]


class NB1Drift(DriftMixin, NeuralBandit1):
    def __init__(self, drift_kw=None, **kw):
        NeuralBandit1.__init__(self, **kw)
        self.init_drift(**(drift_kw or {}))


class NB2Drift(DriftMixin, NeuralBandit2):
    def __init__(self, drift_kw=None, **kw):
        NeuralBandit2.__init__(self, **kw)
        self.init_drift(**(drift_kw or {}))


class NB3Drift(DriftMixin, NeuralBandit3):
    def __init__(self, drift_kw=None, **kw):
        NeuralBandit3.__init__(self, **kw)
        self.init_drift(**(drift_kw or {}))


class CommitteeBandit(NeuralBandit2):
    """Reliability-weighted committee (W-NB when beta=0, gamma=0)."""

    def __init__(self, beta=0.0, tau=0.01, alpha=0.001, **kw):
        super().__init__(**kw)
        self.beta, self.tau, self.alpha = beta, tau, alpha
        self.ema = np.zeros(self.net.M)

    def weights(self):
        w = np.exp(-(self.ema - self.ema.min()) / self.tau)
        return w / w.sum()

    def select(self, active):
        out = self.net.forward(active)
        w = self.weights()
        mean = w @ out
        std = np.sqrt(w @ (out - mean) ** 2)
        P = eps_greedy_probs(mean + self.beta * std, self.gamma)
        k = self.rng.choice(self.net.K, p=P)
        return k, P[k]

    def update(self, active, k, reward, p_k):
        self.ema += self.alpha * ((self.net.out[:, k] - reward) ** 2 - self.ema)
        self.net.update(active, k, reward, 1.0 / p_k)


class CommitteeDrift(DriftMixin, CommitteeBandit):
    def __init__(self, drift_kw=None, **kw):
        CommitteeBandit.__init__(self, **kw)
        self.init_drift(**(drift_kw or {}))


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_t5(policy, env, T, detector=None):
    rewards = np.zeros(T, dtype=np.int8)
    alarms = []
    for t in range(T):
        active, label = env.step(t)
        k, p_k = policy.select(active)
        r = int(k == label)
        policy.update(active, k, r, p_k)
        rewards[t] = r
        if detector is not None and detector.update(r):
            policy.on_drift()
            alarms.append(t)
    return rewards, np.array(alarms, dtype=np.int64)


def build_registry(ph_delta, ph_lambda, ph_min_samples):
    policies = {
        "NB1": (NB1Drift, dict(hidden=25, lr=0.1, gamma=GAMMA)),
        "NB2": (NB2Drift, dict(gamma=GAMMA, gamma_model=GAMMA_MODEL)),
        "NB3": (NB3Drift, dict(gamma=GAMMA, gamma_model=GAMMA_MODEL)),
        "Weighted greedy": (CommitteeDrift, dict(beta=0.0, gamma=0.0)),
    }
    ours = dict(exp3_reset=True, reset_output=True)
    methods = {
        "NB1": dict(base="NB1"),
        "NB1 + ours": dict(base="NB1", detector="ph", drift=ours),
        "NB2": dict(base="NB2"),
        "NB2 + ours": dict(base="NB2", detector="ph", drift=ours),
        "NB2 + oracle + ours": dict(base="NB2", detector="oracle", drift=ours),
        "NB3": dict(base="NB3"),
        "NB3 + ours": dict(base="NB3", detector="ph", drift=ours),
        "LinUCB": dict(base="LinUCB"),
        "Weighted greedy": dict(base="Weighted greedy"),
        "Greedy + drift": dict(base="Weighted greedy", detector="ph", drift=ours),
    }
    ph_params = dict(delta=ph_delta, lam=ph_lambda, min_samples=ph_min_samples)
    return policies, methods, ours, ph_params


def make_build(policies, methods, ph_params):
    def build(spec, seed, drift_every):
        if spec["base"] == "LinUCB":
            policy = LinUCB(seed=seed)
        else:
            cls, kw = policies[spec["base"]]
            policy = cls(drift_kw=spec.get("drift"), seed=seed, **kw)
        det = spec.get("detector")
        detector = (
            PageHinkley(**ph_params) if det == "ph" else
            OracleDetector(drift_every) if det == "oracle" else None
        )
        return policy, detector

    def run_t5_one(name, seed, T, drift_every, active, y):
        start = int(np.random.default_rng(1000 + seed).integers(len(y)))
        env = CovertypeStream(active, y, start, drift_every)
        policy, detector = build(methods[name], seed, drift_every)
        return run_t5(policy, env, T, detector)

    def run_t5_cached(name, seed, T, drift_every, folder, active, y):
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") + f"_s{seed}.npz")
        if os.path.exists(path):
            with np.load(path) as d:
                r, a = d["rewards"], d["alarms"]
            if r.shape != (T,):
                raise ValueError(f"Cache length mismatch: {path}")
            return r, a
        r, a = run_t5_one(name, seed, T, drift_every, active, y)
        np.savez_compressed(path, rewards=r, alarms=a)
        return r, a

    return build, run_t5_one, run_t5_cached


def t5_moving_avg(r, w):
    c = np.cumsum(np.insert(r.astype(float), 0, 0))
    return (c[w:] - c[:-w]) / w


def t5_recovery_times(r, drift_every, w, tol=0.02):
    ma = t5_moving_avg(r, w)
    out = []
    for d in range(drift_every, len(r), drift_every):
        pre = r[d - w:d].mean()
        after = np.flatnonzero(ma[d:] >= pre - tol)
        nxt = min(d + drift_every, len(r)) - w
        out.append(int(after[0]) + w if len(after) and d + after[0] <= nxt else np.nan)
    return out


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

PAPER_MODELS = ["NB1", "NB2", "NB3", "LinUCB", "Weighted greedy", "NB2 + ours", "Greedy + drift"]
DRIFT_MODELS = ["NB2", "NB2 + ours", "Weighted greedy", "Greedy + drift"]
DISPLAY_NAMES = dict(zip(
    PAPER_MODELS,
    ["NeuralBandit1", "NeuralBandit2", "NeuralBandit3", "LinUCB", "W-NB", "NB2 + PH", "AW-NB"],
))

SCENARIOS = {
    "S1": dict(T=1_500_000, drift=500_000, seeds=[0, 1, 2, 3, 4]),
    "S2": dict(T=1_000_000, drift=None, seeds=[0, 1, 2, 3, 4]),
    "S3": dict(T=600_000, drift=200_000, seeds=[0, 1]),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Adaptive Weighted NeuralBandit (AW-NB) experiments")
    p.add_argument("--scenario", default="S1", choices=sorted(SCENARIOS),
                   help="S1 = paper abrupt-drift setting")
    p.add_argument("--run-tag", default="paper_final_v1",
                   help="Cache/results tag under t5_runs/<scenario>_<tag>/")
    p.add_argument("--smoke", action="store_true",
                   help="Short verification run; writes to a separate *_smoke directory")
    p.add_argument("--n-jobs", type=int, default=N_JOBS, help="joblib parallelism (-1 = all cores)")
    p.add_argument("--local-data", default=LOCAL_PATH, help="Fallback Covertype path if UCI fetch fails")
    p.add_argument("--no-plots", action="store_true", help="Skip figure generation")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    X, y = load_covertype(args.local_data)
    Xb = to_binary_features(X)
    print("features:", Xb.shape, "| ones per row: min", Xb.sum(1).min(), "max", Xb.sum(1).max())

    perm = np.random.default_rng(0).permutation(len(y))
    active = np.array([np.flatnonzero(r) for r in Xb[perm]], dtype=np.int16)
    y_arr = (np.asarray(y)[perm] - 1).astype(np.int8)

    ph_delta, ph_lambda, ph_min_samples = 0.01, 100.0, 1_000
    w5, early, match_window = 10_000, 25_000, 50_000

    cfg = dict(SCENARIOS[args.scenario])
    if args.smoke:
        cfg = dict(T=60_000, drift=20_000 if cfg["drift"] else None, seeds=[0])
    print(args.scenario, cfg)

    policies, methods, _, ph_params = build_registry(ph_delta, ph_lambda, ph_min_samples)
    _, _, run_t5_cached = make_build(policies, methods, ph_params)

    run_methods = PAPER_MODELS.copy()
    print("Running:", run_methods)

    t5_t, t5_drift, t5_seeds = cfg["T"], cfg["drift"], cfg["seeds"]
    jobs = [(m, s) for m in run_methods for s in t5_seeds]
    run_dir = f"t5_runs/{args.scenario}_{args.run_tag}" + ("_smoke" if args.smoke else "")
    result_dir = Path(run_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    out = Parallel(n_jobs=args.n_jobs, verbose=10)(
        delayed(run_t5_cached)(m, s, t5_t, t5_drift, run_dir, active, y_arr) for m, s in jobs
    )
    t5_rewards = {m: np.stack([r for (mm, _), (r, _) in zip(jobs, out) if mm == m]) for m in run_methods}
    t5_alarms = {m: [a for (mm, _), (_, a) in zip(jobs, out) if mm == m] for m in run_methods}
    print(f"{args.scenario}: {len(jobs)} runs in {time.time() - t0:.0f}s")
    print("Results directory:", result_dir.resolve())

    drift_pts = list(range(t5_drift, t5_t, t5_drift)) if t5_drift else []

    if not args.no_plots:
        import matplotlib.pyplot as plt

        xs = np.arange(w5, t5_t + 1)
        colors = dict(zip(PAPER_MODELS, ["#9CA3AF", "#2563EB", "#64748B", "#DC2626", "#9333EA", "#D97706", "#059669"]))
        plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
        means = {m: t5_rewards[m].mean(0) for m in PAPER_MODELS}
        ma = {m: t5_moving_avg(r, w5) for m, r in means.items()}

        def draw(ax, m, x, y):
            ax.plot(x, y, label=DISPLAY_NAMES[m], color=colors[m],
                    lw=2.5 if m == "Greedy + drift" else 1.5)

        def save(fig, name):
            for ext in ("pdf", "png"):
                fig.savefig(result_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4.5))
        for m in PAPER_MODELS:
            draw(ax, m, xs, ma[m])
        for d in drift_pts:
            ax.axvline(d, color="gray", ls="--", alpha=.7)
        ax.set(xlabel="Interaction rounds", ylabel="Accuracy", ylim=(0, 1),
               title="Online accuracy under concept drift" if drift_pts else "Online accuracy")
        ax.grid(alpha=.15)
        ax.legend(ncol=2, loc="lower right")
        ax.ticklabel_format(style="plain", axis="x")
        fig.tight_layout()
        save(fig, "paper_accuracy")

        if drift_pts:
            fig, axes = plt.subplots(1, len(drift_pts), figsize=(12, 4), sharey=True, squeeze=False)
            for i, d in enumerate(drift_pts):
                ax = axes[0, i]
                sel = (xs >= d - 20_000) & (xs <= d + 150_000)
                for m in DRIFT_MODELS:
                    draw(ax, m, xs[sel] - d, ma[m][sel])
                ax.axvline(0, color="gray", ls="--")
                ax.set(title=f"Drift {i + 1}: round {d:,}", xlabel="Rounds relative to drift", ylim=(.3, .85))
                ax.grid(alpha=.15)
            axes[0, 0].set_ylabel("Accuracy")
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
            fig.tight_layout(rect=[0, 0, 1, .88])
            save(fig, "paper_drift_recovery")

        fig, ax = plt.subplots(figsize=(10, 4.5))
        x = np.arange(1, t5_t + 1)
        idx = np.unique(np.r_[np.arange(0, t5_t, 100), t5_t - 1])
        for m in PAPER_MODELS:
            draw(ax, m, x[idx], np.cumsum(1 - means[m])[idx])
        for d in drift_pts:
            ax.axvline(d, color="gray", ls="--", alpha=.7)
        ax.set(xlabel="Interaction rounds", ylabel="Cumulative regret", title="Cumulative regret comparison")
        ax.grid(alpha=.15)
        ax.legend(ncol=2, loc="upper left")
        ax.ticklabel_format(style="plain", axis="both")
        fig.tight_layout()
        save(fig, "paper_cumulative_regret")

    rows = []
    for m, R in t5_rewards.items():
        for seed, r, alarms in zip(t5_seeds, R, t5_alarms[m]):
            ma = t5_moving_avg(r, w5)
            hits = np.flatnonzero(ma >= .70)
            row = dict(
                method=m, seed=seed, overall_accuracy=r.mean(),
                final_accuracy=r[-100_000:].mean() if len(r) >= 100_000 else r.mean(),
                cumulative_reward=int(r.sum()), cumulative_regret=int(len(r) - r.sum()),
                first_10k=r[:10_000].mean(), first_50k=r[:50_000].mean(),
                rounds_to_70=int(hits[0] + w5) if len(hits) else np.nan,
            )
            if drift_pts:
                rec = np.array(t5_recovery_times(r, t5_drift, w5), float)
                row.update(
                    early_accuracy=np.mean([
                        r[d:min(d + early, d + t5_drift, len(r))].mean() for d in drift_pts
                    ]),
                    recovery=np.nanmean(rec) if np.isfinite(rec).any() else np.nan,
                    unrecovered=int(np.isnan(rec).sum()),
                )
            if methods[m].get("detector"):
                delays, false = detection_stats(alarms, t5_t, t5_drift, match_window)
                row.update(
                    detection_delay=np.nanmean(delays) if np.isfinite(delays).any() else np.nan,
                    missed=int(np.isnan(delays).sum()),
                    false_alarms=false,
                    alarms=len(alarms),
                )
            rows.append(row)

    raw = pd.DataFrame(rows)
    raw.to_csv(result_dir / "per_seed.csv", index=False)
    summary = raw.drop(columns="seed").groupby("method", sort=False).agg(["mean", "std"])
    summary.to_csv(result_dir / "summary.csv")

    def fmt(m, col, scale=1, dec=2):
        v = raw.loc[raw.method == m, col].dropna() * scale
        if v.empty:
            return "—"
        return f"{v.mean():,.{dec}f} ± {v.std():,.{dec}f}" if len(v) > 1 else f"{v.mean():,.{dec}f}"

    def export_table(table_rows, name):
        df = pd.DataFrame(table_rows)
        df.to_csv(result_dir / f"{name}.csv", index=False)
        print(name)
        print(df.to_string(index=False))
        return df

    export_table([
        {
            "Method": DISPLAY_NAMES[m],
            "Overall accuracy (%)": fmt(m, "overall_accuracy", 100),
            "Final accuracy (%)": fmt(m, "final_accuracy", 100),
            "Cumulative reward": fmt(m, "cumulative_reward", dec=0),
            "Cumulative regret": fmt(m, "cumulative_regret", dec=0),
            "First 50k accuracy (%)": fmt(m, "first_50k", 100),
            "Rounds to 70%": fmt(m, "rounds_to_70", dec=0),
        }
        for m in PAPER_MODELS
    ], "paper_table1_performance")

    if drift_pts:
        drift_rows = []
        for m in DRIFT_MODELS:
            sub = raw[raw.method == m]
            det = bool(methods[m].get("detector"))
            drift_rows.append({
                "Method": DISPLAY_NAMES[m],
                "Early post-drift accuracy (%)": fmt(m, "early_accuracy", 100),
                "Recovery rounds": fmt(m, "recovery", dec=0),
                "Unrecovered events": int(sub.unrecovered.sum()),
                "Detection delay": fmt(m, "detection_delay", dec=0) if det else "—",
                "Missed detections": int(sub.missed.sum()) if det else "—",
                "False alarms per run": fmt(m, "false_alarms") if det else "—",
            })
        export_table(drift_rows, "paper_table2_drift")

    comparisons = [
        ("Weighted greedy policy", "Weighted greedy", "NB2"),
        ("Drift adaptation on NB2", "NB2 + ours", "NB2"),
        ("Drift adaptation on W-NB", "Greedy + drift", "Weighted greedy"),
        ("Weighted greedy with drift adaptation", "Greedy + drift", "NB2 + ours"),
    ]
    po = raw.pivot(index="seed", columns="method", values="overall_accuracy")
    pf = raw.pivot(index="seed", columns="method", values="final_accuracy")
    abl_rows = []
    for component, a, b in comparisons:
        d = 100 * (po[a] - po[b])
        f = 100 * (pf[a] - pf[b])
        abl_rows.append({
            "Component": component,
            "Treatment": a,
            "Control": b,
            "Overall change (pp)": d.mean(),
            "Overall SD (pp)": d.std(),
            "Final change (pp)": f.mean(),
            "Final SD (pp)": f.std(),
        })
    export_table(abl_rows, "paper_table3_ablation")
    print("Done. Results saved to", result_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
