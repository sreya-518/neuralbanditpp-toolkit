"""Frozen global-refresh linear baselines for the deterministic rotation streams."""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def select_arm(columns, values, inverse, beta, thompson, width):
    # The score and normal draws use the archived linear.py arithmetic and order.
    best = 0
    best_score = -1e300
    for k in range(beta.shape[0]):
        mean = 0.0
        q = 0.0
        for p in range(len(columns)):
            j = columns[p]
            mean += values[p] * beta[k, j]
            product = 0.0
            for p2 in range(len(columns)):
                product += values[p2] * inverse[k, j, columns[p2]]
            q += values[p] * product
        uncertainty = width * math.sqrt(max(q, 0.0))
        if thompson:
            uncertainty *= np.random.standard_normal()
        score = mean + uncertainty
        if score > best_score:
            best_score = score
            best = k
    return best


@njit(cache=True, nogil=True)
def delayed_linear(indptr, indices, values, labels, n_arms, d, horizon, start, drift,
                   seed, thompson, width, ridge, refresh, log_every, trace=False):
    """Accumulate all chosen-arm outer products and scalar rewards; expose a snapshot each block."""
    np.random.seed(seed)
    gram = np.zeros((n_arms, d, d))
    inverse = np.zeros_like(gram)
    for k in range(n_arms):
        for j in range(d):
            gram[k, j, j] = ridge
            inverse[k, j, j] = 1 / ridge
    rhs = np.zeros((n_arms, d))
    beta = np.zeros_like(rhs)
    actions = np.empty(horizon if trace else 0, dtype=np.int64)
    cumulative = np.empty(horizon // log_every, dtype=np.int64)
    n_correct = 0
    for t in range(horizon):
        if t > 0 and t % refresh == 0:
            for k in range(n_arms):
                inverse[k] = np.linalg.inv(gram[k])
                beta[k] = inverse[k] @ rhs[k]
        i = (start + t) % len(labels)
        a, b = indptr[i], indptr[i + 1]
        columns = indices[a:b]
        xs = values[a:b]
        arm = select_arm(columns, xs, inverse, beta, thompson, width)
        # The evaluator reveals one binary reward after selection.
        correct_arm = (labels[i] + (t // drift if drift else 0)) % n_arms
        reward = int(arm == correct_arm)
        if trace:
            actions[t] = arm
        for p in range(len(columns)):
            j = columns[p]
            rhs[arm, j] += reward * xs[p]
            for p2 in range(len(columns)):
                gram[arm, j, columns[p2]] += xs[p] * xs[p2]
        n_correct += reward
        if (t + 1) % log_every == 0:
            cumulative[t // log_every] = n_correct
    return cumulative, actions
