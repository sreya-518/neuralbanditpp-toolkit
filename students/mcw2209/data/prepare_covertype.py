"""Download and encode UCI Covertype into the 94-binary-feature context of
Allesiardo et al. (2014), "A Neural Networks Committee for the Contextual Bandit Problem".

Encoding (see docs/assumptions.md):
  * 10 continuous columns -> 5 equal-frequency bins each, one-hot   (50 features)
  * 4 wilderness-area one-hot columns, kept as-is                     (4 features)
  * 40 soil-type one-hot columns, kept as-is                          (40 features)
  * Bin edges are the 20/40/60/80% quantiles of the FULL dataset (offline).
    A value v falls in bin b = #{edges <= v}, i.e. bins are [e_{b-1}, e_b).
  * Labels 1..7 are mapped to arms 0..6.
  * Rows are shuffled once with a fixed seed; the permutation is saved.

Usage:
    python data/prepare_covertype.py                 # download if needed, write npz
    python data/prepare_covertype.py --raw path.gz   # use an existing raw file
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz"
RAW_SHA256 = "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771"

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_RAW = DATA_DIR / "raw" / "covtype.data.gz"
DEFAULT_OUT = DATA_DIR / "processed" / "covertype_94.npz"

N_ROWS = 581_012
N_CONTINUOUS = 10
N_WILDERNESS = 4
N_SOIL = 40
N_BINS = 5
N_FEATURES = N_CONTINUOUS * N_BINS + N_WILDERNESS + N_SOIL  # 94
N_CLASSES = 7
DEFAULT_SHUFFLE_SEED = 0

CONTINUOUS_NAMES = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]


def feature_names() -> list[str]:
    names = [f"{c}_bin{b}" for c in CONTINUOUS_NAMES for b in range(N_BINS)]
    names += [f"Wilderness_Area{i + 1}" for i in range(N_WILDERNESS)]
    names += [f"Soil_Type{i + 1}" for i in range(N_SOIL)]
    assert len(names) == N_FEATURES
    return names


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest: Path, url: str = URL) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def load_raw(path: Path) -> np.ndarray:
    """Read covtype.data(.gz) into an (N, 55) int64 array."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        raw = np.loadtxt(io.BytesIO(f.read()), delimiter=",", dtype=np.int64)
    if raw.ndim != 2 or raw.shape[1] != N_CONTINUOUS + N_WILDERNESS + N_SOIL + 1:
        raise ValueError(f"unexpected raw shape {raw.shape}")
    return raw


def compute_bin_edges(continuous: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Equal-frequency inner edges, shape (n_cols, n_bins - 1), from the full data."""
    qs = np.arange(1, n_bins) / n_bins
    return np.quantile(continuous, qs, axis=0).T


def one_hot_bins(continuous: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Map each continuous column to a one-hot over len(edges[j]) + 1 bins."""
    n, d = continuous.shape
    n_bins = edges.shape[1] + 1
    out = np.zeros((n, d * n_bins), dtype=np.uint8)
    rows = np.arange(n)
    for j in range(d):
        b = np.searchsorted(edges[j], continuous[:, j], side="right")
        out[rows, j * n_bins + b] = 1
    return out


def encode(raw: np.ndarray, edges: np.ndarray | None = None):
    """raw (N, 55) -> X (N, 94) uint8, y (N,) int8 in [0, 6], edges (10, 4)."""
    cont = raw[:, :N_CONTINUOUS]
    cat = raw[:, N_CONTINUOUS : N_CONTINUOUS + N_WILDERNESS + N_SOIL]
    labels = raw[:, -1]
    if not np.all(np.isin(cat, (0, 1))):
        raise ValueError("wilderness/soil columns are not binary")
    if labels.min() < 1 or labels.max() > N_CLASSES:
        raise ValueError(f"labels outside 1..{N_CLASSES}")
    if edges is None:
        edges = compute_bin_edges(cont)
    X = np.concatenate([one_hot_bins(cont, edges), cat.astype(np.uint8)], axis=1)
    y = (labels - 1).astype(np.int8)
    assert X.shape[1] == N_FEATURES, X.shape
    return X, y, edges


def shuffle(X: np.ndarray, y: np.ndarray, seed: int):
    perm = np.random.default_rng(seed).permutation(len(y))
    return X[perm], y[perm], perm


def prepare(raw_path: Path, out_path: Path, seed: int, verify: bool = True) -> Path:
    if not raw_path.exists():
        download(raw_path)
    if verify:
        digest = sha256_of(raw_path)
        if digest != RAW_SHA256:
            raise RuntimeError(f"sha256 mismatch for {raw_path}: {digest}")

    raw = load_raw(raw_path)
    if raw.shape[0] != N_ROWS:
        raise ValueError(f"expected {N_ROWS} rows, got {raw.shape[0]}")
    X, y, edges = encode(raw)
    X, y, perm = shuffle(X, y, seed)
    assert X.shape == (N_ROWS, 94)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=X,
        y=y,
        perm=perm,
        bin_edges=edges,
        feature_names=np.array(feature_names()),
        shuffle_seed=np.int64(seed),
        raw_sha256=np.array(RAW_SHA256),
    )
    counts = np.bincount(y, minlength=N_CLASSES)
    print(f"Wrote {out_path}: X {X.shape} {X.dtype}, y {y.shape}, class counts {counts.tolist()}")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="raw covtype.data(.gz); downloaded if missing")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=DEFAULT_SHUFFLE_SEED, help="one-time shuffle seed")
    p.add_argument("--no-verify", action="store_true", help="skip sha256 check of the raw file")
    a = p.parse_args()
    prepare(a.raw, a.out, a.seed, verify=not a.no_verify)


if __name__ == "__main__":
    main()
