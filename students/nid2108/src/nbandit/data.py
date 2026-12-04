"""Forest Cover Type data pipeline, following Allesiardo et al. (2014), Section 5.

Preprocessing (as described in the paper):
  * each of the 10 continuous variables -> equal-frequency binning into 5 bins -> 5 binary columns
  * the categorical variables (4 wilderness areas, 40 soil types) are already one-hot
  => 10*5 + 4 + 40 = 94 binary context features, 7 classes (= 7 actions).

Every row has exactly one active bin per continuous variable, one wilderness flag and one soil flag,
so each context has exactly 12 active features. Besides the dense 0/1 matrix we store the indices of
these active features (`active`), which lets the online algorithms do sparse forward/backward passes.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "covtype.data.gz"
PROCESSED_PATH = DATA_DIR / "processed" / "covtype_binary.npz"

COVTYPE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz"
COVTYPE_SHA256 = "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771"

N_BINS = 5
N_ROWS = 581_012
CONTINUOUS = [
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
WILDERNESS = [f"Wilderness_Area_{i + 1}" for i in range(4)]
SOIL = [f"Soil_Type_{i + 1}" for i in range(40)]
TARGET = "Cover_Type"
COLUMNS = CONTINUOUS + WILDERNESS + SOIL + [TARGET]
CLASS_NAMES = [
    "Spruce/Fir",
    "Lodgepole Pine",
    "Ponderosa Pine",
    "Cottonwood/Willow",
    "Aspen",
    "Douglas-fir",
    "Krummholz",
]


@dataclass(frozen=True)
class CovtypeData:
    X: np.ndarray  # (N, 94) uint8, binary contexts
    active: np.ndarray  # (N, 12) int16, indices of the non-zero features of each row
    y: np.ndarray  # (N,) int8, class label in 0..6
    feature_names: list[str]
    bin_edges: dict[str, list[float]]

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def d(self) -> int:
        return self.X.shape[1]

    @property
    def k(self) -> int:
        return int(self.y.max()) + 1


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(path: Path = RAW_PATH, url: str = COVTYPE_URL) -> Path:
    """Download covtype.data.gz from UCI (if needed) and verify its checksum."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading {url} -> {path}")
        tmp = path.with_suffix(".part")
        # Use certifi's CA bundle: python.org builds on macOS ship without system certificates by default.
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, context=ctx) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(path)
    digest = _sha256(path)
    if digest != COVTYPE_SHA256:
        raise RuntimeError(
            f"Checksum mismatch for {path}: got {digest}, expected {COVTYPE_SHA256}. "
            "Delete the file and re-run to download it again."
        )
    return path


def preprocess(raw_path: Path = RAW_PATH) -> CovtypeData:
    """Turn the raw UCI file into the 94-dim binary representation used in the paper."""
    df = pd.read_csv(raw_path, header=None, names=COLUMNS)
    assert len(df) == N_ROWS, f"expected {N_ROWS} rows, got {len(df)}"

    blocks, names, bin_edges = [], [], {}
    for col in CONTINUOUS:
        # Equal-frequency binning. All 10 features have 5 distinct quantile edges on this dataset;
        # duplicates="raise" makes sure we notice if that ever stops being true.
        codes, edges = pd.qcut(df[col], N_BINS, labels=False, retbins=True, duplicates="raise")
        onehot = np.zeros((len(df), N_BINS), dtype=np.uint8)
        onehot[np.arange(len(df)), codes.to_numpy()] = 1
        blocks.append(onehot)
        names += [f"{col}_bin{b}" for b in range(N_BINS)]
        bin_edges[col] = [float(e) for e in edges]

    cat = WILDERNESS + SOIL
    blocks.append(df[cat].to_numpy(dtype=np.uint8))
    names += cat

    X = np.ascontiguousarray(np.hstack(blocks))
    y = (df[TARGET].to_numpy() - 1).astype(np.int8)

    row_nnz = X.sum(axis=1)
    if not np.all(row_nnz == len(CONTINUOUS) + 2):
        raise ValueError("Unexpected number of active features per row; check the one-hot columns.")
    active = np.nonzero(X)[1].reshape(len(X), -1).astype(np.int16)

    return CovtypeData(X=X, active=active, y=y, feature_names=names, bin_edges=bin_edges)


def save_processed(data: CovtypeData, path: Path = PROCESSED_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=data.X,
        active=data.active,
        y=data.y,
        feature_names=np.array(data.feature_names),
        bin_edges=json.dumps(data.bin_edges),
    )


def load_covtype(path: Path = PROCESSED_PATH, rebuild: bool = False) -> CovtypeData:
    """Load the preprocessed dataset, building it from the raw UCI file on first use."""
    if rebuild or not path.exists():
        data = preprocess(download_raw())
        save_processed(data, path)
        return data
    z = np.load(path, allow_pickle=False)
    return CovtypeData(
        X=z["X"],
        active=z["active"],
        y=z["y"],
        feature_names=[str(s) for s in z["feature_names"]],
        bin_edges=json.loads(str(z["bin_edges"])),
    )
