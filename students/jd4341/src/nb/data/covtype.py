"""Forest Covertype (UCI) recoded as 94 binary features, cached under data/."""
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_covtype

N_CONTINUOUS = 10
N_BINS = 5
N_BINARY = 44
N_FEATURES = N_CONTINUOUS * N_BINS + N_BINARY
N_ACTIVE = N_CONTINUOUS + 2
N_CLASSES = 7

DATA_DIR = Path(__file__).resolve().parents[3] / "data"


def fetch_raw(data_dir=DATA_DIR):
    """Raw (581012, 54) features and labels in 0..6; downloaded on first use."""
    data_dir.mkdir(parents=True, exist_ok=True)
    raw = fetch_covtype(data_home=str(data_dir))
    return raw.data, raw.target.astype(np.int64) - 1


def binarize(X):
    """One-hot 5 equal-frequency bins per continuous column, then the 44 binary columns."""
    n = len(X)
    B = np.zeros((n, N_FEATURES), dtype=np.uint8)
    quantiles = np.linspace(0, 1, N_BINS + 1)[1:-1]
    for j in range(N_CONTINUOUS):
        edges = np.quantile(X[:, j], quantiles)
        B[np.arange(n), j * N_BINS + np.searchsorted(edges, X[:, j], side="right")] = 1
    B[:, N_CONTINUOUS * N_BINS:] = X[:, N_CONTINUOUS:] != 0
    return B


def load(data_dir=DATA_DIR):
    """Contexts as (n, 12) sorted active-feature indices, and labels in 0..6."""
    cache = data_dir / "covtype94.npz"
    if not cache.exists():
        X, y = fetch_raw(data_dir)
        rows, cols = np.nonzero(binarize(X))
        if not np.all(np.bincount(rows, minlength=len(X)) == N_ACTIVE):
            raise ValueError(f"expected exactly {N_ACTIVE} active features per row")
        active = cols.reshape(len(X), N_ACTIVE).astype(np.int8)
        np.savez_compressed(cache, active=active, labels=y.astype(np.int8))
    with np.load(cache) as z:
        return z["active"], z["labels"]
