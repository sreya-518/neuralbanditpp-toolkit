"""Forest Cover Type preprocessing exactly as in Section 5 of the paper:
10 continuous variables -> 5 equal-frequency bins each (50 binary features),
4 wilderness + 40 soil binary columns -> 94 binary features, 7 actions (classes).

Every row has exactly 14 active features, so contexts are stored sparsely."""
import gzip
import os

import numpy as np

N_CONT = 10
N_BINS = 5


def load_raw(path=None):
    """Return X (n,54) and y (n,) with y in 0..6.

    Looks for data/covtype.data.gz (UCI file) first, then falls back to sklearn."""
    if path is None:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(here, "data", "covtype.data.gz")
    if os.path.exists(path):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as f:
            Xy = np.loadtxt(f, delimiter=",", dtype=np.int64)
        return Xy[:, :-1], Xy[:, -1] - 1
    from sklearn.datasets import fetch_covtype
    d = fetch_covtype()
    return d.data.astype(np.int64), d.target.astype(np.int64) - 1


def encode(X):
    """Binary recoding -> sparse (idx, val) with 14 active entries per row."""
    n = X.shape[0]
    idx = np.zeros((n, N_CONT + 2), dtype=np.int32)
    for j in range(N_CONT):
        col = X[:, j].astype(np.float64)
        edges = np.quantile(col, [0.2, 0.4, 0.6, 0.8])
        bins = np.searchsorted(edges, col, side="right")  # 0..4
        idx[:, j] = j * N_BINS + bins
    wild = X[:, 10:14]
    soil = X[:, 14:54]
    idx[:, N_CONT] = N_CONT * N_BINS + np.argmax(wild, axis=1)
    idx[:, N_CONT + 1] = N_CONT * N_BINS + 4 + np.argmax(soil, axis=1)
    val = np.ones(idx.shape, dtype=np.float64)
    D = N_CONT * N_BINS + 4 + 40
    return idx, val, D


def synthetic(n=60000, seed=0):
    """Stand-in with the same shape as Forest Cover (54 raw columns, 7 classes),
    labelled by a random two-layer teacher. Only for smoke tests."""
    rng = np.random.default_rng(seed)
    cont = rng.normal(size=(n, N_CONT))
    wild = np.eye(4, dtype=np.int64)[rng.integers(0, 4, n)]
    soil = np.eye(40, dtype=np.int64)[rng.integers(0, 40, n)]
    feats = np.hstack([cont, wild, soil * 0.5])
    Wt = rng.normal(size=(feats.shape[1], 32))
    Vt = rng.normal(size=(32, 7))
    logits = np.tanh(feats @ Wt) @ Vt
    y = np.argmax(logits + 0.5 * rng.normal(size=logits.shape), axis=1)
    X = np.hstack([np.round(cont * 100).astype(np.int64), wild, soil])
    return X, y


def reward_table(y, K=7, n_segments=1):
    """R[s, r, k] = 1 iff action k is the correct class after s circular class swaps
    (1->2, 2->3, ..., 7->1), the paper's non-stationary protocol."""
    n = y.shape[0]
    R = np.zeros((n_segments, n, K), dtype=np.uint8)  # 0/1 rewards, 4x less memory
    rows = np.arange(n)
    for s in range(n_segments):
        R[s, rows, (y + s) % K] = 1
    return R
