"""Linear baselines used by Allesiardo et al. (2014): LinUCB, linear Thompson sampling, Banditron.

All three keep one linear model per arm ("disjoint" models) and read contexts in
CSR form, like the committee simulator.  They return the same first three logs
(cumulative reward, cumulative expected regret, cumulative exploration count).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .env import arm_means, draw_reward, stream_label, record_reward

LIN_UCB = 0
LIN_TS = 1


@njit(cache=True, nogil=True)
def run_linear(
    indptr,
    indices,
    values,
    labels,
    n_arms,
    n_features,
    horizon,
    start,
    drift_period,
    env_mode,
    p_hit,
    p_miss,
    p_bonus,
    run_seed,
    mode,
    width,
    ridge,
    log_every,
):
    """LinUCB (Li et al., 2010) or linear Thompson sampling (Agrawal & Goyal, 2013).

    One ridge regression per arm, maintained with the Sherman-Morrison formula.
    ``width`` is the confidence multiplier (alpha of LinUCB) or the posterior
    scale (v of Thompson sampling).  For Thompson sampling the scalar score
    ``x' theta`` of each arm is sampled directly from its exact Gaussian law,
    ``N(x' theta_k, width^2 x' A_k^{-1} x)``, which is distributed exactly as the
    score of a sampled parameter vector because the arms' posteriors are independent.
    """
    n = indptr.shape[0] - 1
    np.random.seed(run_seed)
    d = n_features
    Ainv = np.zeros((n_arms, d, d))
    for k in range(n_arms):
        for j in range(d):
            Ainv[k, j, j] = 1.0 / ridge
    theta = np.zeros((n_arms, d))
    u = np.empty(d)
    means = np.empty(n_arms)
    quads = np.empty(n_arms)

    L = horizon // log_every
    cum_reward = np.zeros(L)
    cum_regret = np.zeros(L)
    cum_explore = np.zeros(L)
    tot_reward = 0.0
    tot_regret = 0.0
    tot_explore = 0.0
    means_env = np.empty(n_arms)
    li = 0

    for t in range(horizon):
        i = (start + t) % n
        lab = arm_means(stream_label(labels, i, t), t, drift_period, n_arms, env_mode, p_hit, p_miss, p_bonus, means_env)
        p0 = indptr[i]
        p1 = indptr[i + 1]

        best = 0
        best_score = -1e300
        greedy = 0
        greedy_mean = -1e300
        for k in range(n_arms):
            mean = 0.0
            for p in range(p0, p1):
                mean += values[p] * theta[k, indices[p]]
            q = 0.0
            Ak = Ainv[k]
            for p in range(p0, p1):
                row = Ak[indices[p]]
                s = 0.0
                for p2 in range(p0, p1):
                    s += values[p2] * row[indices[p2]]
                q += values[p] * s
            if q < 0.0:
                q = 0.0
            means[k] = mean
            quads[k] = q
            if mode == LIN_UCB:
                score = mean + width * math.sqrt(q)
            else:
                score = mean + width * math.sqrt(q) * np.random.standard_normal()
            if score > best_score:
                best_score = score
                best = k
            if mean > greedy_mean:
                greedy_mean = mean
                greedy = k
        arm = best

        reward = draw_reward(means_env[arm])
        record_reward(labels, t, reward)
        tot_reward += reward
        tot_regret += means_env[lab] - means_env[arm]
        if arm != greedy:
            tot_explore += 1.0

        # rank-one update of the played arm
        Aa = Ainv[arm]
        for j in range(d):
            s = 0.0
            row = Aa[j]
            for p in range(p0, p1):
                s += values[p] * row[indices[p]]
            u[j] = s
        denom = 1.0 + quads[arm]
        coef = (reward - means[arm]) / denom
        for j in range(d):
            theta[arm, j] += coef * u[j]
            uj = u[j] / denom
            row = Aa[j]
            for j2 in range(d):
                row[j2] -= uj * u[j2]

        if (t + 1) % log_every == 0 and li < L:
            cum_reward[li] = tot_reward
            cum_regret[li] = tot_regret
            cum_explore[li] = tot_explore
            li += 1

    return cum_reward, cum_regret, cum_explore


@njit(cache=True, nogil=True)
def run_banditron(
    indptr,
    indices,
    values,
    labels,
    n_arms,
    n_features,
    horizon,
    start,
    drift_period,
    env_mode,
    p_hit,
    p_miss,
    p_bonus,
    run_seed,
    gamma,
    log_every,
):
    """Banditron (Kakade, Shalev-Shwartz and Tewari, 2008).

    ``W <- W + U`` with ``U[r] = x (1[reward] 1[r = played] / P(played) - 1[r = greedy])``.
    """
    n = indptr.shape[0] - 1
    np.random.seed(run_seed)
    W = np.zeros((n_arms, n_features))
    P = np.empty(n_arms)

    L = horizon // log_every
    cum_reward = np.zeros(L)
    cum_regret = np.zeros(L)
    cum_explore = np.zeros(L)
    tot_reward = 0.0
    tot_regret = 0.0
    tot_explore = 0.0
    means_env = np.empty(n_arms)
    li = 0

    for t in range(horizon):
        i = (start + t) % n
        lab = arm_means(stream_label(labels, i, t), t, drift_period, n_arms, env_mode, p_hit, p_miss, p_bonus, means_env)
        p0 = indptr[i]
        p1 = indptr[i + 1]

        best = 0
        best_score = -1e300
        for k in range(n_arms):
            s = 0.0
            for p in range(p0, p1):
                s += values[p] * W[k, indices[p]]
            if s > best_score:
                best_score = s
                best = k
        for k in range(n_arms):
            P[k] = gamma / n_arms
        P[best] += 1.0 - gamma
        uu = np.random.random()
        acc = 0.0
        arm = n_arms - 1
        for k in range(n_arms):
            acc += P[k]
            if uu < acc:
                arm = k
                break

        reward = draw_reward(means_env[arm])
        record_reward(labels, t, reward)
        tot_reward += reward
        tot_regret += means_env[lab] - means_env[arm]
        if arm != best:
            tot_explore += 1.0

        if reward > 0.0:
            c = 1.0 / P[arm]
            for p in range(p0, p1):
                W[arm, indices[p]] += c * values[p]
        for p in range(p0, p1):
            W[best, indices[p]] -= values[p]

        if (t + 1) % log_every == 0 and li < L:
            cum_reward[li] = tot_reward
            cum_regret[li] = tot_regret
            cum_explore[li] = tot_explore
            li += 1

    return cum_reward, cum_regret, cum_explore
