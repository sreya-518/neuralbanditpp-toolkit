"""Data: the Forest Cover Type data set, turned into a contextual-bandit stream.
Every row of the data set is one round, the agent sees the row's features (the "context"),
picks one of the 7 cover types (the "arm"), and only learns whether its pick was right (reward 1) or wrong (0).

Two encodings of the 10 continuous features (elevation, slope, distances, ...):
"paper": in the original paper's encoding each continuous feature is cut into 5 equal-frequency bins,
               giving 94 binary features (50 bins + 4 wilderness areas + 40 soil types), 12 of them active per row.

"multires": in my encoding: each continuous feature is binned at four resolutions at once (5, 10, 20 and
               40 bins), giving 794 binary features, 42 active per row. Coarse bins let the network generalise,
               fine bins let it be precise. It is still sparse 0/1 input, so every learner runs unchanged.

A context is stored as the list of its active feature indices (the inputs are 0/1, so a hidden unit's
pre-activation is simply the sum of the weights of the active inputs, this makes the networks fast)."""

import os
from pathlib import Path
import numpy as np
from numba import njit

K = int(os.environ.get("NBPP_N_ARMS", "7"))   # number of arms (7 cover types, the EV-battery task sets 4)
N_CONT = 10                # continuous features in the raw data
RESOLUTIONS = {"paper": [5], "multires": [5, 10, 20, 40]}
DATA_DIR = Path(__file__).resolve().parents[1] / "data" 

"""Raw features (581,012 x 54) and labels 0..6. Uses data/covtype.data if present, otherwise downloads it"""
def load_covertype(data_dir=DATA_DIR):
    local, cache = Path(data_dir) / "covtype.data", Path(data_dir) / "covtype.npy"
    if cache.exists():
        a = np.load(cache)
        return a[:, :54], a[:, 54].astype(np.int64) - 1
    if local.exists():
        a = np.loadtxt(local, delimiter=",")
        np.save(cache, a)
        return a[:, :54], a[:, 54].astype(np.int64) - 1
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=31)
    return ds.data.features.to_numpy(float), ds.data.targets.to_numpy().ravel().astype(np.int64) - 1

"""Raw rows -> (active feature indices per row, total number of binary features)"""
def encode(X, encoding="paper"):
    cols, offset = [], 0
    for j in range(N_CONT):
        for n_bins in RESOLUTIONS[encoding]:
            edges = np.unique(np.quantile(X[:, j], np.linspace(0, 1, n_bins + 1)[1:-1]))
            cols.append(offset + np.searchsorted(edges, X[:, j], side="right"))
            offset += n_bins
    cols.append(offset + X[:, 10:14].argmax(1)); offset += 4          # wilderness area (one of 4)
    cols.append(offset + X[:, 14:54].argmax(1)); offset += 40         # soil type (one of 40)
    return np.column_stack(cols).astype(np.int32), offset

""" Shuffled data set (same shuffle as the reproduction: RandomState(0)), encoded. Returns (idx, labels, n_features, raw_features)"""
def load_stream(encoding="paper", seed=0, data_dir=DATA_DIR):
    X, y = load_covertype(data_dir)
    perm = np.random.RandomState(seed).permutation(len(y))
    X, y = X[perm], y[perm]
    idx, n_features = encode(X, encoding)
    return idx, y, n_features, X

"""The agent learns online on the first 80% of rows, the last 20% are never seen and are used to
measure held-out accuracy at the end, so the score cannot come from memorising rows"""
def train_test_split(n, test_fraction=0.2):
    n_train = int((1 - test_fraction) * n)
    return np.arange(n_train), np.arange(n_train, n)

"""Label drift used in the paper: every `drift_every` steps all class labels rotate by one (1->2, ..., 7->1).
The meaning of the arms changes, but what the features say about the plot does not"""
@njit(cache=True)
def true_label(label, t, drift_every):
    return (label + (t // drift_every if drift_every > 0 else 0)) % K

"""Bin every column of a continuous feature matrix at the encoding's resolutions, with quantile edges fitted on
fit_rows only (used by the EV-battery and LLM-routing data). Returns (active indices per row, n_features)"""
def encode_continuous(X, fit_rows, encoding):
    cols, offset = [], 0
    for j in range(X.shape[1]):
        for n_bins in RESOLUTIONS[encoding]:
            edges = np.unique(np.quantile(X[fit_rows, j], np.linspace(0, 1, n_bins + 1)[1:-1]))
            cols.append(offset + np.searchsorted(edges, X[:, j], side="right"))
            offset += len(edges) + 1
    return np.column_stack(cols).astype(np.int32), offset
