"""LinUCB (Li et al., 2010) - the classical contextual-bandit baseline (algorithms/).

One ridge regression per arm predicts the reward from the context, the arm with the best optimistic estimate (mean + alpha * uncertainty) is played,
the inverse matrices are updated with the Sherman-Morrison formula, cost grows with (number of features)^2, so it is run on the paper encoding (94 features).
"""
import numpy as np
from numba import njit
from ..data import K, true_label

@njit(cache=True)
def dense(x, n_features):
    v = np.zeros(n_features)
    for j in x:
        v[j] = 1.0
    return v

"""Returns (reward per step, held-out accuracy, held-out predictions)"""
@njit(cache=True)
def run_linucb(idx, labels, T, drift_every, n_features, alpha, seed, hidx, hlab):
    np.random.seed(seed)
    A_inv = np.zeros((K, n_features, n_features)); b = np.zeros((K, n_features))
    for k in range(K):
        A_inv[k] = np.eye(n_features)
    rewards = np.zeros(T, np.uint8)
    ucb = np.empty(K)
    for t in range(T):
        i = t % len(idx)
        y = true_label(labels[i], t, drift_every)
        x = dense(idx[i], n_features)
        for k in range(K):
            ucb[k] = (A_inv[k] @ b[k]) @ x + alpha * np.sqrt(x @ (A_inv[k] @ x))
        arm = np.argmax(ucb)
        r = 1.0 if arm == y else 0.0
        Ax = A_inv[arm] @ x
        A_inv[arm] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)
        b[arm] += r * x
        rewards[t] = r
    theta = np.zeros((K, n_features))
    for k in range(K):
        theta[k] = A_inv[k] @ b[k]
    correct = 0
    hpred = np.zeros(len(hidx), np.int64)                   # held-out predictions (for per-class scores)
    for q in range(len(hidx)):
        x = dense(hidx[q], n_features)
        best = np.argmax(theta @ x)
        hpred[q] = best
        if best == true_label(hlab[q], T - 1, drift_every):
            correct += 1
    return rewards, correct / max(len(hidx), 1), hpred
