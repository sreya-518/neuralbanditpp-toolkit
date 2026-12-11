"""Neural exploration baselines with gradient-based confidence widths.

``run_neural_ucb`` implements streaming, per-arm versions of NeuralUCB (Zhou, Li
and Gu, 2020) and Neural Thompson Sampling (Zhang, Zhou, Li and Gu, 2021):

* one network per arm with the architecture of the committee members (one
  sigmoid hidden layer, sigmoid output), so that only the exploration rule differs;
* the confidence width of arm ``k`` is ``nu * sqrt(g' Z_k^{-1} g)`` where ``g`` is
  the gradient of the network output with respect to its weights and ``Z_k`` is
  the *diagonal* of ``lam I + sum g g'`` over the rounds in which ``k`` was played
  (the diagonal approximation used in the authors' released NeuralUCB code);
* one stochastic gradient step on the played arm per round (the published
  algorithms retrain on the whole history every round, which is not feasible
  over millions of rounds).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .committee import _sigmoid
from .env import ENV_NAMES, arm_means, draw_reward

MODE_UCB = 0
MODE_TS = 1


@njit(cache=True, nogil=True)
def run_neural_ucb(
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
    hidden,
    lr,
    loss_type,
    init_seed,
    run_seed,
    init_scale,
    mode,
    nu,
    lam,
    log_every,
):
    n = labels.shape[0]
    C_ = hidden
    np.random.seed(init_seed)
    W1 = np.empty((n_arms, n_features, C_))
    W2 = np.empty((n_arms, C_))
    for k in range(n_arms):
        for j in range(n_features):
            for h in range(C_):
                W1[k, j, h] = (2.0 * np.random.random() - 1.0) * init_scale
        for h in range(C_):
            W2[k, h] = (2.0 * np.random.random() - 1.0) * init_scale
    Z1 = np.full((n_arms, n_features, C_), lam)
    Z2 = np.full((n_arms, C_), lam)
    np.random.seed(run_seed)

    act = np.empty(C_)
    hid = np.empty((n_arms, C_))
    out = np.empty(n_arms)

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
        lab = arm_means(labels[i], t, drift_period, n_arms, env_mode, p_hit, p_miss, p_bonus, means_env)
        p0 = indptr[i]
        p1 = indptr[i + 1]

        best = 0
        best_score = -1e300
        greedy = 0
        greedy_out = -1e300
        for k in range(n_arms):
            for h in range(C_):
                act[h] = 0.0
            W1k = W1[k]
            for p in range(p0, p1):
                row = W1k[indices[p]]
                v = values[p]
                for h in range(C_):
                    act[h] += v * row[h]
            z = 0.0
            for h in range(C_):
                hid[k, h] = _sigmoid(act[h])
                z += W2[k, h] * hid[k, h]
            o = _sigmoid(z)
            out[k] = o
            # squared norm of the output gradient in the metric Z_k^{-1}
            do = o * (1.0 - o)
            q = 0.0
            for h in range(C_):
                s = hid[k, h]
                g2 = do * s
                q += g2 * g2 / Z2[k, h]
                gh = do * W2[k, h] * s * (1.0 - s)
                for p in range(p0, p1):
                    g1 = gh * values[p]
                    q += g1 * g1 / Z1[k, indices[p], h]
            width = nu * math.sqrt(q)
            if mode == MODE_UCB:
                score = o + width
            else:
                score = o + width * np.random.standard_normal()
            if score > best_score:
                best_score = score
                best = k
            if o > greedy_out:
                greedy_out = o
                greedy = k
        arm = best

        reward = draw_reward(means_env[arm])
        tot_reward += reward
        tot_regret += means_env[lab] - means_env[arm]
        if arm != greedy:
            tot_explore += 1.0

        # update the diagonal design matrix and take one gradient step on the played arm
        o = out[arm]
        do = o * (1.0 - o)
        if loss_type == 0:
            d_out = (o - reward) * do
        else:
            d_out = o - reward
        for h in range(C_):
            s = hid[arm, h]
            g2 = do * s
            Z2[arm, h] += g2 * g2
            gh = do * W2[arm, h] * s * (1.0 - s)
            dh = lr * d_out * W2[arm, h] * s * (1.0 - s)
            W2[arm, h] -= lr * d_out * s
            for p in range(p0, p1):
                j = indices[p]
                v = values[p]
                g1 = gh * v
                Z1[arm, j, h] += g1 * g1
                W1[arm, j, h] -= v * dh

        if (t + 1) % log_every == 0 and li < L:
            cum_reward[li] = tot_reward
            cum_regret[li] = tot_regret
            cum_explore[li] = tot_explore
            li += 1

    return cum_reward, cum_regret, cum_explore


def run_neural_ucb_spec(ds, spec, start, init_seed, run_seed):
    p = dict(hidden=100, lr=1.0, loss=0, mode="ucb", nu=0.1, lam=1.0, init_scale=0.5)
    unknown = set(spec.params) - set(p)
    if unknown:
        raise KeyError(f"unknown neural_ucb parameters: {sorted(unknown)}")
    p.update(spec.params)
    out = run_neural_ucb(
        ds.indptr, ds.indices, ds.values, ds.labels, ds.n_arms, ds.n_features,
        spec.horizon, start, spec.drift_period, ENV_NAMES[spec.env], spec.p_hit, spec.p_miss, spec.p_bonus,
        int(p["hidden"]), float(p["lr"]), int(p["loss"]), init_seed, run_seed, float(p["init_scale"]),
        MODE_UCB if p["mode"] == "ucb" else MODE_TS, float(p["nu"]), float(p["lam"]), spec.log_every,
    )
    return dict(cum_reward=out[0], cum_regret=out[1], cum_explore=out[2])
