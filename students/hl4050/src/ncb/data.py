"""Dataset loading and preprocessing.

Every dataset is returned as a :class:`BanditDataset`: contexts in CSR form
(``indptr``, ``indices``, ``values``), integer class labels in ``[0, n_arms)``
and the input dimension.  The CSR form lets one compiled kernel serve both the
sparse binary encoding used by Allesiardo et al. (2014) and dense inputs.

Classification data are turned into a contextual bandit in the usual way: each
class is an arm and the reward of an arm is 1 when it equals the (possibly
drifted) class label and 0 otherwise.
"""
from __future__ import annotations

import gzip
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

COVTYPE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz"
COVTYPE_SHA256 = "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771"


@dataclass
class BanditDataset:
    """A classification dataset in CSR form, ready for the bandit simulator."""

    name: str
    indptr: np.ndarray  # int64, shape (n + 1,)
    indices: np.ndarray  # int32, shape (nnz,)
    values: np.ndarray  # float64, shape (nnz,)
    labels: np.ndarray  # int64, shape (n,), values in [0, n_arms)
    n_features: int
    n_arms: int

    @property
    def n(self) -> int:
        return int(self.labels.shape[0])

    def dense(self) -> np.ndarray:
        """Dense (n, n_features) view of the contexts (for linear baselines and tests)."""
        out = np.zeros((self.n, self.n_features), dtype=np.float64)
        rows = np.repeat(np.arange(self.n), np.diff(self.indptr))
        out[rows, self.indices] = self.values
        return out

    def csr(self):
        return self.indptr, self.indices, self.values


def dense_to_csr(X: np.ndarray):
    """Convert a dense matrix to CSR arrays, dropping exact zeros."""
    X = np.asarray(X, dtype=np.float64)
    mask = X != 0.0
    counts = mask.sum(axis=1)
    indptr = np.zeros(X.shape[0] + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    rows, cols = np.nonzero(mask)  # row-major order, so already grouped by row
    return indptr, cols.astype(np.int32), X[rows, cols].astype(np.float64)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _covtype_raw(data_dir: Path = DATA_DIR) -> np.ndarray:
    """Return the raw Covertype table (581012 x 55, int) from the UCI file (checksum verified)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / "covtype_raw.npz"
    if cache.exists():
        return np.load(cache)["raw"].astype(np.int32)
    gz = data_dir / "covtype.data.gz"
    if not gz.exists():
        print(f"Downloading Covertype from {COVTYPE_URL} ...")
        urllib.request.urlretrieve(COVTYPE_URL, gz)
    digest = _sha256(gz)
    if digest != COVTYPE_SHA256:
        raise ValueError(f"checksum mismatch for {gz}: {digest}")
    with gzip.open(gz, "rt") as f:
        raw = np.loadtxt(f, delimiter=",", dtype=np.int32)
    if raw.shape != (581012, 55):
        raise ValueError(f"unexpected Covertype shape {raw.shape}")
    np.savez_compressed(cache, raw=raw.astype(np.int16))
    return raw


def load_covtype_binary(shuffle_seed: int = 0, n_bins: int = 5, data_dir: Path = DATA_DIR) -> BanditDataset:
    """Covertype with the encoding of Allesiardo et al. (2014), Section 5.

    Each of the 10 continuous variables is recoded into ``n_bins`` equal-frequency
    binary indicators (50 inputs) and the 44 binary columns (4 wilderness areas,
    40 soil types) are kept, which gives 94 binary inputs with exactly 12 active
    inputs per example.  Rows are shuffled once with ``shuffle_seed``.
    """
    raw = _covtype_raw(data_dir)
    n = raw.shape[0]
    cont = raw[:, :10]
    binary = raw[:, 10:54]
    labels = raw[:, 54].astype(np.int64) - 1

    cols = np.empty((n, 12), dtype=np.int32)
    for j in range(10):
        col = cont[:, j]
        edges = np.quantile(col, np.arange(1, n_bins) / n_bins)
        b = np.searchsorted(edges, col, side="right")  # 0 .. n_bins - 1
        cols[:, j] = j * n_bins + b
    wild = binary[:, :4]
    soil = binary[:, 4:]
    if not (np.all(wild.sum(axis=1) == 1) and np.all(soil.sum(axis=1) == 1)):
        raise ValueError("Covertype wilderness/soil columns are not one-hot")
    cols[:, 10] = 10 * n_bins + wild.argmax(axis=1)
    cols[:, 11] = 10 * n_bins + 4 + soil.argmax(axis=1)

    perm = np.random.default_rng(shuffle_seed).permutation(n)
    cols = cols[perm]
    labels = labels[perm]

    indptr = np.arange(0, 12 * n + 1, 12, dtype=np.int64)
    indices = np.ascontiguousarray(cols.reshape(-1))
    values = np.ones(12 * n, dtype=np.float64)
    return BanditDataset("covtype-binary", indptr, indices, values, labels, 10 * n_bins + 44, 7)


def _standardise_with_bias(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = (X - mu) / sd
    return np.hstack([Z, np.ones((Z.shape[0], 1))])


def load_covtype_dense(shuffle_seed: int = 0, data_dir: Path = DATA_DIR) -> BanditDataset:
    """Covertype with standardised continuous inputs, the binary columns and a bias input (55 inputs)."""
    raw = _covtype_raw(data_dir)
    n = raw.shape[0]
    cont = raw[:, :10].astype(np.float64)
    cont = (cont - cont.mean(axis=0)) / cont.std(axis=0)
    X = np.hstack([cont, raw[:, 10:54].astype(np.float64), np.ones((n, 1))])
    labels = raw[:, 54].astype(np.int64) - 1
    perm = np.random.default_rng(shuffle_seed).permutation(n)
    indptr, indices, values = dense_to_csr(X[perm])
    return BanditDataset("covtype-dense", indptr, indices, values, labels[perm], X.shape[1], 7)


def load_openml(name: str, shuffle_seed: int = 0, data_dir: Path = DATA_DIR) -> BanditDataset:
    """Load an all-numeric classification dataset from OpenML (cached) and add a bias input.

    Supported names: ``shuttle``, ``letter``, ``pendigits``, ``satimage``, ``mnist``.
    Features are standardised, except for MNIST, whose pixels are scaled to
    [0, 1] so that the contexts stay sparse.  Rows are shuffled once with
    ``shuffle_seed``.
    """
    spec = {
        "shuttle": ("shuttle", 1),
        "letter": ("letter", 1),
        "pendigits": ("pendigits", 1),
        "satimage": ("satimage", 1),
        "mnist": ("mnist_784", 1),
    }
    if name not in spec:
        raise KeyError(f"unknown dataset {name!r}")
    cache = data_dir / f"openml_{name}.npz"
    if cache.exists():
        z = np.load(cache)
        X, y = z["X"], z["y"]
    else:
        from sklearn.datasets import fetch_openml

        oml_name, version = spec[name]
        # The pure-Python ARFF parser returns plain arrays and works with every pandas version.
        bunch = fetch_openml(oml_name, version=version, as_frame=False, parser="liac-arff")
        X = np.nan_to_num(np.asarray(bunch.data, dtype=np.float64), nan=0.0)
        _classes, y = np.unique(np.array([str(v) for v in bunch.target]), return_inverse=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, X=X.astype(np.float32), y=y)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if name == "mnist":
        X = np.hstack([X / 255.0, np.ones((X.shape[0], 1))])
    else:
        X = _standardise_with_bias(X)
    perm = np.random.default_rng(shuffle_seed).permutation(X.shape[0])
    indptr, indices, values = dense_to_csr(X[perm])
    return BanditDataset(name, indptr, indices, values, y[perm], X.shape[1], int(y.max()) + 1)


def load_dataset(name: str, shuffle_seed: int = 0) -> BanditDataset:
    if name in ("covtype", "covtype-binary"):
        return load_covtype_binary(shuffle_seed)
    if name == "covtype-dense":
        return load_covtype_dense(shuffle_seed)
    return load_openml(name, shuffle_seed)


def lookup_table_accuracy(ds: BanditDataset) -> float:
    """Best accuracy any deterministic function of the encoded context can reach on ``ds``.

    Rows with an identical encoded context are grouped and the majority class of
    each group is predicted.  This is the ceiling for every policy that only
    sees the encoded context, when the stream is the dataset played in a loop.
    """
    width = int(np.diff(ds.indptr).max())
    if not np.all(np.diff(ds.indptr) == width):
        raise ValueError("lookup_table_accuracy needs a fixed number of active inputs per row")
    keys = ds.indices.reshape(ds.n, width).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    counts = np.zeros((inv.max() + 1, ds.n_arms), dtype=np.int64)
    np.add.at(counts, (inv, ds.labels), 1)
    return float(counts.max(axis=1).sum() / ds.n)
