"""Baselines from the paper: Banditron, LinUCB (disjoint), Contextual Thompson Sampling (disjoint).

All kernels exploit the binary sparse contexts (exactly `nnz` active features, x_j = 1).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _sample(p):
    u = np.random.random()
    c = 0.0
    for i in range(p.shape[0]):
        c += p[i]
        if u < c:
            return i
    return p.shape[0] - 1


@njit(cache=True)
def _argmax_random_ties(s):
    """argmax with uniform random tie-breaking; draws random numbers only for ties at the maximum."""
    best = s.max()
    idx = -1
    n_ties = 0
    for i in range(s.shape[0]):
        if s[i] == best:
            n_ties += 1
            if n_ties == 1 or np.random.random() < 1.0 / n_ties:
                idx = i
    return idx


@njit(cache=True)
def run_banditron(active, rows, labels, K, D, gamma, seed):
    """Banditron (Kakade, Shalev-Shwartz & Tewari, ICML 2008).

    W <- W + U, with U[r] = x * (1[y = k~] 1[r = k~] / P(r) - 1[r = k^]).
    """
    np.random.seed(seed)
    T = rows.shape[0]
    W = np.zeros((K, D))
    s = np.zeros(K)
    p = np.zeros(K)
    rewards = np.zeros(T, dtype=np.int8)
    greedy_ok = np.zeros(T, dtype=np.int8)
    for t in range(T):
        act = active[rows[t]]
        label = labels[t]
        for k in range(K):
            v = 0.0
            for jj in range(act.shape[0]):
                v += W[k, act[jj]]
            s[k] = v
        k_hat = _argmax_random_ties(s)
        for k in range(K):
            p[k] = gamma / K
        p[k_hat] += 1.0 - gamma
        k_play = _sample(p)
        hit = k_play == label
        rewards[t] = 1 if hit else 0
        greedy_ok[t] = 1 if k_hat == label else 0
        for jj in range(act.shape[0]):
            j = act[jj]
            W[k_hat, j] -= 1.0
            if hit:
                W[k_play, j] += 1.0 / p[k_play]
    return rewards, greedy_ok


@njit(cache=True)
def run_linear_ucb_ts(active, rows, labels, K, D, alpha, ts, seed):
    """Disjoint linear models per arm with ridge regression (A = I + sum x x^T, b = sum r x).

    ts = False: LinUCB (Li et al., WWW 2010):      score = theta.x + alpha * sqrt(x^T A^-1 x)
    ts = True : Contextual Thompson Sampling       score = theta.x + alpha * sqrt(x^T A^-1 x) * N(0,1)
                (Agrawal & Goyal, ICML 2013; alpha = v). Sampling the scalar x.mu~ is exactly equivalent
                to sampling mu~ ~ N(theta, v^2 A^-1) and taking its dot product with x.
    A^-1 is maintained with Sherman-Morrison updates.
    """
    np.random.seed(seed)
    T = rows.shape[0]
    A_inv = np.zeros((K, D, D))
    for k in range(K):
        for i in range(D):
            A_inv[k, i, i] = 1.0
    b = np.zeros((K, D))
    U = np.zeros((K, D))  # U[k] = A_inv[k] @ x
    s = np.zeros(K)
    var = np.zeros(K)
    rewards = np.zeros(T, dtype=np.int8)
    greedy_ok = np.zeros(T, dtype=np.int8)
    mean = np.zeros(K)
    for t in range(T):
        act = active[rows[t]]
        label = labels[t]
        for k in range(K):
            for i in range(D):
                v = 0.0
                for jj in range(act.shape[0]):
                    v += A_inv[k, i, act[jj]]
                U[k, i] = v
            m = 0.0
            for i in range(D):
                m += b[k, i] * U[k, i]
            q = 0.0
            for jj in range(act.shape[0]):
                q += U[k, act[jj]]
            var[k] = q
            mean[k] = m
            if ts:
                s[k] = m + alpha * math.sqrt(max(q, 0.0)) * np.random.standard_normal()
            else:
                s[k] = m + alpha * math.sqrt(max(q, 0.0))
        k_play = _argmax_random_ties(s)
        hit = k_play == label
        rewards[t] = 1 if hit else 0
        greedy_ok[t] = 1 if np.argmax(mean) == label else 0  # diagnostic only: no RNG use
        # Sherman-Morrison: A_inv <- A_inv - u u^T / (1 + x^T u)
        k = k_play
        denom = 1.0 + var[k]
        for i in range(D):
            ui = U[k, i] / denom
            for j in range(D):
                A_inv[k, i, j] -= ui * U[k, j]
        if hit:
            for jj in range(act.shape[0]):
                b[k, act[jj]] += 1.0
    return rewards, greedy_ok


def run_banditron_algo(data, stream, *, gamma=0.05, seed=0):
    rng = np.random.default_rng(seed)
    r, g = run_banditron(data.active, stream.rows, stream.labels, data.k, data.d,
                         float(gamma), int(rng.integers(2**31 - 1)))
    return {"rewards": r, "greedy_ok": g}


def run_linucb_algo(data, stream, *, alpha=0.5, seed=0):
    rng = np.random.default_rng(seed)
    r, g = run_linear_ucb_ts(data.active, stream.rows, stream.labels, data.k, data.d,
                             float(alpha), False, int(rng.integers(2**31 - 1)))
    return {"rewards": r, "greedy_ok": g}


def run_cts_algo(data, stream, *, v=0.25, seed=0):
    rng = np.random.default_rng(seed)
    r, g = run_linear_ucb_ts(data.active, stream.rows, stream.labels, data.k, data.d,
                             float(v), True, int(rng.integers(2**31 - 1)))
    return {"rewards": r, "greedy_ok": g}
