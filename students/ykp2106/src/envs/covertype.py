"""Forest Cover Type contextual-bandit environment (paper §5).

Paper §5: 581,012 rows, 7 classes (actions), 10 continuous variables turned into
5 equal-frequency binary bins each, plus 44 binary variables -> 94 binary
features, exactly 12 of which are active in every row. Reward is 1 iff the
chosen action equals the (possibly drifted) class label.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_ACTIONS = 7
DIM = 94
N_ACTIVE = 12
DRIFT_PERIOD = 500_000
DATA_DIR = Path("data")

_N_CONT = 10


def equal_frequency_onehot(col: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Equal-frequency one-hot binning of one variable (paper §5).

    Rank-based split with ties broken by stable original order, so every bin has
    size floor(n/n_bins) or ceil(n/n_bins) even for heavily tied variables
    (REPRODUCTION D11). Returns uint8 of shape (n, n_bins).
    """
    n = len(col)
    order = np.argsort(col, kind="stable")
    bins = np.empty(n, dtype=np.int64)
    bins[order] = np.arange(n) * n_bins // n
    out = np.zeros((n, n_bins), dtype=np.uint8)
    out[np.arange(n), bins] = 1
    return out


def encode_features(raw: np.ndarray) -> np.ndarray:
    """(n, 54) raw covertype features -> (n, 94) uint8 (paper §5).

    10 continuous variables x 5 equal-frequency bins, then the 44 binary
    columns (4 wilderness + 40 soil) unchanged.
    """
    parts = [equal_frequency_onehot(raw[:, j], 5) for j in range(_N_CONT)]
    parts.append(raw[:, _N_CONT:].astype(np.uint8))
    return np.hstack(parts)


@dataclass(frozen=True)
class CovertypeData:
    """Encoded dataset: dense binary X, active indices per row, labels 0..6."""

    X: np.ndarray       # uint8 (n, 94)
    active: np.ndarray  # int32 (n, 12)
    y: np.ndarray       # int8 (n,)


def _bin_report(raw: np.ndarray, n_bins: int = 5) -> dict:
    report = {}
    for j in range(_N_CONT):
        s = np.sort(raw[:, j], kind="stable")
        n = len(s)
        starts = [int(np.searchsorted(np.arange(n) * n_bins // n, b)) for b in range(n_bins)]
        sizes = np.diff(starts + [n]).tolist()
        report[f"var_{j}"] = {
            "n_bins": n_bins,
            "bin_sizes": sizes,
            "edges": [float(s[i]) for i in starts[1:]],
        }
    return report


def load_covertype(data_dir: Path = DATA_DIR) -> CovertypeData:
    """Download (sklearn fetch_covtype), encode and cache the dataset (paper §5)."""
    proc = Path(data_dir) / "processed"
    cache = proc / "covertype.npz"
    if cache.exists():
        z = np.load(cache)
        return CovertypeData(X=z["X"], active=z["active"], y=z["y"])
    from sklearn.datasets import fetch_covtype

    raw_ds = fetch_covtype(data_home=Path(data_dir) / "raw")
    raw = np.asarray(raw_ds.data, dtype=np.float64)
    X = encode_features(raw)
    counts = X.sum(1)
    if not (counts == N_ACTIVE).all():
        raise RuntimeError(f"expected {N_ACTIVE} active features per row; got counts {np.unique(counts, return_counts=True)}")
    active = np.nonzero(X)[1].reshape(-1, N_ACTIVE).astype(np.int32)
    y = (np.asarray(raw_ds.target) - 1).astype(np.int8)
    proc.mkdir(parents=True, exist_ok=True)
    # Atomic writes (tmp then os.replace); the npz is the cache marker, so it goes last.
    bins_path = proc / "covertype_bins.json"
    bins_tmp = bins_path.with_name(bins_path.name + ".tmp")
    bins_tmp.write_text(json.dumps(_bin_report(raw), indent=2))
    os.replace(bins_tmp, bins_path)
    cache_tmp = cache.with_name(cache.name + ".tmp")
    with open(cache_tmp, "wb") as f:
        np.savez_compressed(f, X=X, active=active, y=y)
    os.replace(cache_tmp, cache)
    return CovertypeData(X=X, active=active, y=y)


class CovertypeStream:
    """Looping, seeded stream over the dataset with optional label drift (paper §5).

    Row order: seeded permutation (D2) read from a random start (D9), wrapping
    around (D8). With drift, labels are cyclically shifted by one class every
    ``drift_period`` steps (D10).
    """

    def __init__(self, data: CovertypeData, rng: np.random.Generator,
                 drift: bool = False, drift_period: int = DRIFT_PERIOD) -> None:
        self.data = data
        self.n_actions = N_ACTIONS
        self.dim = DIM
        self.n = int(data.y.shape[0])
        self.drift = drift
        self.drift_period = drift_period
        self.perm = rng.permutation(self.n)
        self.start = int(rng.integers(self.n))

    def row(self, t: int) -> int:
        return int(self.perm[(self.start + t) % self.n])

    def label_shift(self, t: int) -> int:
        return (t // self.drift_period) % self.n_actions if self.drift else 0

    def label(self, t: int) -> int:
        return (int(self.data.y[self.row(t)]) + self.label_shift(t)) % self.n_actions

    def context(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        r = self.row(t)
        return self.data.active[r], self.data.X[r].astype(np.float64)

    def reward(self, t: int, action: int) -> int:
        return int(action == self.label(t))


def make_stream(env: str, data: CovertypeData, rng: np.random.Generator,
                drift_period: int = DRIFT_PERIOD) -> CovertypeStream:
    """``"covertype"`` -> stationary, ``"covertype_drift"`` -> drifting."""
    if env not in ("covertype", "covertype_drift"):
        raise ValueError(f"unknown env {env!r}")
    return CovertypeStream(data, rng, drift=(env == "covertype_drift"), drift_period=drift_period)
