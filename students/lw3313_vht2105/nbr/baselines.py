"""Baselines from the paper (LinUCB, Contextual Thompson Sampling, Banditron, Random)
plus fixed-arm policies, all on the same sparse (idx, val) stream as the committee."""
import math

import numpy as np
from numba import njit

ALG_RANDOM = 0
ALG_LINUCB = 1
ALG_LINTS = 2
ALG_BANDITRON = 3
ALG_FIXED = 4


@njit(cache=True)
def run_baseline(idx, val, R, rows, seg, active_from, D, alg, alpha, v, gamma, fixed_arm,
                 seed):
    """alpha: LinUCB width, v: CTS posterior scale, gamma: Banditron exploration."""
    np.random.seed(seed)
    T = rows.shape[0]
    K = R.shape[2]
    rewards = np.zeros(T, dtype=np.float32)
    actions = np.zeros(T, dtype=np.int16)

    # disjoint linear models: A_inv[k] (D,D), b[k] (D)
    lin = alg == ALG_LINUCB or alg == ALG_LINTS
    Dl = D if lin else 1
    A_inv = np.zeros((K, Dl, Dl))
    b = np.zeros((K, Dl))
    theta = np.zeros((K, Dl))
    if lin:
        for k in range(K):
            for i in range(D):
                A_inv[k, i, i] = 1.0
    Wb = np.zeros((K, D)) if alg == ALG_BANDITRON else np.zeros((K, 1))
    score = np.zeros(K)
    nnz = idx.shape[1]
    Ax = np.zeros(Dl)

    for t in range(T):
        r = rows[t]
        s = seg[t]
        n_active = 0
        for k in range(K):
            if active_from[k] <= t:
                n_active += 1

        if alg == ALG_RANDOM:
            u = np.random.randint(n_active)
            a = -1
            cnt = 0
            for k in range(K):
                if active_from[k] <= t:
                    if cnt == u:
                        a = k
                    cnt += 1
        elif alg == ALG_FIXED:
            a = fixed_arm
        elif lin:
            for k in range(K):
                if active_from[k] > t:
                    score[k] = -1e18
                    continue
                mu = 0.0
                for j in range(nnz):
                    mu += theta[k, idx[r, j]] * val[r, j]
                q = 0.0
                for j1 in range(nnz):
                    i1 = idx[r, j1]
                    for j2 in range(nnz):
                        q += val[r, j1] * A_inv[k, i1, idx[r, j2]] * val[r, j2]
                sd = math.sqrt(max(q, 0.0))
                if alg == ALG_LINUCB:
                    score[k] = mu + alpha * sd
                else:
                    # disjoint linear TS: theta_k.x ~ N(mu, v^2 x'A^-1 x) exactly
                    score[k] = mu + v * sd * np.random.standard_normal()
            a = 0
            for k in range(1, K):
                if score[k] > score[a]:
                    a = k
        else:  # Banditron (Kakade et al., 2008)
            best = 0
            bv = -1e18
            for k in range(K):
                if active_from[k] > t:
                    continue
                sc = 0.0
                for j in range(nnz):
                    sc += Wb[k, idx[r, j]] * val[r, j]
                if sc > bv:
                    bv = sc
                    best = k
            u = np.random.random()
            if u < gamma:
                cnt = np.random.randint(n_active)
                a = -1
                c2 = 0
                for k in range(K):
                    if active_from[k] <= t:
                        if c2 == cnt:
                            a = k
                        c2 += 1
            else:
                a = best
            pa = gamma / n_active + (1.0 - gamma if a == best else 0.0)

        y = float(R[s, r, a])
        rewards[t] = y
        actions[t] = a

        if lin:
            # Sherman-Morrison update of A_inv[a]
            for i in range(D):
                acc = 0.0
                for j in range(nnz):
                    acc += A_inv[a, i, idx[r, j]] * val[r, j]
                Ax[i] = acc
            den = 1.0
            for j in range(nnz):
                den += val[r, j] * Ax[idx[r, j]]
            for i in range(D):
                if Ax[i] == 0.0:
                    continue
                f = Ax[i] / den
                for i2 in range(D):
                    A_inv[a, i, i2] -= f * Ax[i2]
            for j in range(nnz):
                b[a, idx[r, j]] += y * val[r, j]
            for i in range(D):
                acc = 0.0
                for i2 in range(D):
                    acc += A_inv[a, i, i2] * b[a, i2]
                theta[a, i] = acc
        elif alg == ALG_BANDITRON:
            # U = x (1[y_tilde correct]/P(y_tilde) e_tilde - e_hat); reward y in [0,1]
            for j in range(nnz):
                Wb[a, idx[r, j]] += (y / pa) * val[r, j]
                Wb[best, idx[r, j]] -= val[r, j]
    return rewards, actions
