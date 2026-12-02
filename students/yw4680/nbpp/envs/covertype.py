"""Forest Cover Type as a 7-armed contextual bandit (Sec. 5 of the paper).

Each of the 10 continuous variables is recoded into 5 equal-frequency binary
variables and the 4 wilderness + 40 soil indicators are kept, giving 94
binary features with exactly 12 active per row.  Contexts are stored as the
indices of their active features.  The 7 cover types are the arms; playing
the true class pays 1, anything else 0.  Non-stationarity rotates the
classes (1->2, ..., 7->1) every ``drift_every`` rounds.
"""
from __future__ import annotations

import gzip
import os
import zipfile

import numpy as np
import pandas as pd

N_ARMS = 7
N_FEATURES = 94
N_BINS = 5


def binarize(raw):
    n = len(raw)
    cols = []
    for j in range(10):                           # equal-frequency bins (ties split by order)
        ranks = np.empty(n, dtype=np.int64)
        ranks[np.argsort(raw[:, j], kind="stable")] = np.arange(n)
        cols.append(j * N_BINS + ranks * N_BINS // n)
    cols.append(50 + raw[:, 10:14].argmax(axis=1))   # wilderness area
    cols.append(54 + raw[:, 14:54].argmax(axis=1))   # soil type
    assert (raw[:, 10:14].sum(1) == 1).all() and (raw[:, 14:54].sum(1) == 1).all()
    return np.stack(cols, axis=1).astype(np.int16)


def load_covertype(data_dir="data", seed=0):
    """Return (active-feature indices (N, 12), labels (N,)) shuffled once."""
    cache = os.path.join(data_dir, "covertype_binary.npz")
    if not os.path.exists(cache):
        with zipfile.ZipFile(os.path.join(data_dir, "covertype.zip")) as z, \
                z.open("covtype.data.gz") as f:
            raw = pd.read_csv(gzip.GzipFile(fileobj=f), header=None).to_numpy()
        idx = binarize(raw[:, :54])
        y = (raw[:, 54] - 1).astype(np.int8)
        perm = np.random.default_rng(seed).permutation(len(y))
        np.savez_compressed(cache, idx=idx[perm], y=y[perm])
    z = np.load(cache)
    return z["idx"], z["y"]
