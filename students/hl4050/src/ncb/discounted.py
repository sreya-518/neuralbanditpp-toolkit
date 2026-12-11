"""Exponentially discounted ridge regression using a square-root information factor.

An arm stores a triangular factor of its weighted design and the correspondingly
rotated response column. Givens rotations update both columns. Discounting
both by rho**(elapsed/2) decays the prior and all observations. A numerical rank
tolerance handles directions in which the original identity prior has vanished.
"""
import math

import numpy as np
from numba import njit

from .committee import _sample, _sigmoid


@njit(cache=True)
def variance(R, x, tol, work):
    # ||R^{-T} x||^2, with a floor at the numerical rank tolerance.
    for i in range(len(x)):
        v = x[i]
        for j in range(i):
            v -= R[j, i] * work[j]
        work[i] = v / max(R[i,i], tol)
    return np.dot(work, work)


@njit(cache=True)
def append_row(R, z, theta, row, y, decay):
    """QR-update the augmented system [R z; row y], then solve."""
    d = len(row)
    for i in range(d):
        a = R[i,i] * decay
        b = row[i]
        norm = math.hypot(a, b)
        c = 1. if norm == 0. else a / norm
        s = 0. if norm == 0. else b / norm
        R[i,i] = norm
        for j in range(i+1,d):
            r = R[i,j] * decay
            xj = row[j]
            R[i,j] = c*r + s*xj
            row[j] = c*xj - s*r
        zi = z[i]*decay
        z[i] = c*zi + s*y
        y = c*y - s*zi
    tol = 1e-12 * max(1., R.max())
    for i in range(d-1,-1,-1):
        v = z[i]
        for j in range(i+1,d):
            v -= R[i,j] * theta[j]
        theta[i] = v / R[i,i] if R[i,i] > tol else 0.
    return tol


@njit(cache=True, nogil=True)
def ridge_stream(indptr, indices, values, targets, start, K, d, seed,
                 rho, width, feature_count, feature_seed):
    if not 0 < rho <= 1:
        raise ValueError("rho must lie in (0,1]")
    dim = feature_count if feature_count else d
    np.random.seed(feature_seed)
    projection = np.random.uniform(-.5,.5,(d,feature_count))
    np.random.seed(seed)
    R = np.zeros((K,dim,dim))
    for k in range(K):
        for j in range(dim):
            R[k,j,j] = 1.
    z = np.zeros((K,dim))
    theta = np.zeros((K,dim))
    tol = np.full(K,1e-12)
    last = np.full(K,-1)
    x = np.empty(dim)
    work = np.empty(dim)
    tmp = np.empty(dim)
    scores = np.empty(K)
    means = np.empty(K)
    p = np.empty(K)
    reward = np.empty(len(targets),dtype=np.uint8)
    exploration = np.empty(len(targets),dtype=np.uint8)
    for t in range(len(targets)):
        row = (start + t) % (len(indptr)-1)
        x[:] = 0.
        for pos in range(indptr[row], indptr[row+1]):
            j = indices[pos]
            if feature_count:
                for k in range(dim):
                    x[k] += values[pos] * projection[j,k]
            else:
                x[j] = values[pos]
        if feature_count:
            for j in range(dim):
                x[j] = _sigmoid(x[j])
        for k in range(K):
            means[k] = np.dot(theta[k],x)
            scores[k] = means[k]
            if not feature_count:
                q = variance(R[k], x, tol[k], work)
                decay = max(1e-150, rho ** ((t-last[k])*.5))
                scores[k] += width * math.sqrt(q) / decay
        arm = np.argmax(scores)
        if feature_count:
            p[:] = .005 / K
            p[arm] += .995
            arm = _sample(p,K)
        reward[t] = arm == targets[t]
        exploration[t] = arm != np.argmax(means)
        tmp[:] = x
        tol[arm] = append_row(R[arm], z[arm], theta[arm], tmp, float(reward[t]),
                              rho ** ((t-last[arm])*.5))
        last[arm] = t
    return reward, exploration
