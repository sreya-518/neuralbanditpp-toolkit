"""Read, validate, and encode Covertype as the paper's 94 binary features.

The raw file is comma-separated text without a header, optionally gzip-compressed.
Columns contain 10 numeric features, 4 wilderness indicators, 40 soil indicators,
and the class label. Importing this module does not download or write files.
Downloading and saving require explicit function calls.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import numpy as np

from configs.stationary import CONFIG


# Both experiments share data settings; drift only changes environment labels.
DATA_CONFIG = CONFIG["data"]
PREPROCESSING_CONFIG = DATA_CONFIG["preprocessing"]
EXPECTED_ROWS = DATA_CONFIG["expected_rows"]
RAW_FEATURES = DATA_CONFIG["raw_features"]
CONTEXT_DIM = DATA_CONFIG["context_dim"]
N_ACTIONS = DATA_CONFIG["n_actions"]
NUMERIC_FEATURES = PREPROCESSING_CONFIG["numeric_features"]
BINS_PER_FEATURE = PREPROCESSING_CONFIG["bins_per_feature"]

# The 10 numeric, 4 wilderness, and 40 soil columns define the raw data schema.
if (RAW_FEATURES, NUMERIC_FEATURES, N_ACTIONS) != (54, 10, 7):
    raise ValueError("Configuration does not match the UCI Covertype schema or class count")
if not isinstance(BINS_PER_FEATURE, int) or BINS_PER_FEATURE < 2:
    raise ValueError("bins_per_feature must be an integer of at least 2")
if CONTEXT_DIM != NUMERIC_FEATURES * BINS_PER_FEATURE + RAW_FEATURES - NUMERIC_FEATURES:
    raise ValueError("context_dim does not match the configured bin count")
if PREPROCESSING_CONFIG["quantile_fit_scope"] != "full_dataset_features_only":
    raise ValueError("Only full_dataset_features_only quantile fitting is supported")
if PREPROCESSING_CONFIG["bin_boundary_side"] not in ("left", "right"):
    raise ValueError("bin_boundary_side must be left or right")


SOURCE_PAGE = "https://archive.ics.uci.edu/dataset/31/covertype"
SOURCE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz"
PREPROCESSING_VERSION = 1


@dataclass
class PreparedData:
    """Provide contexts to policies and original labels (1..7) to the environment.

    With the current configuration, bin_edges has shape (10, 4) and stores
    internal quantile boundaries for reproducing the encoding.
    """

    contexts: np.ndarray
    labels: np.ndarray
    bin_edges: np.ndarray
    metadata: dict


def sha256_file(path: str | Path) -> str:
    """Hash the file's raw bytes, including compression when present."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_raw(
    cache_dir: str | Path,
    *,
    expected_sha256: str | None = None,
    timeout: float = 60,
) -> Path:
    """Explicitly download to a cache, reusing existing files without overwriting.

    No authoritative checksum is bundled. Callers may supply a known SHA256;
    prepare_data also records the actual file checksum in metadata.
    A successful download does not imply successful table validation.
    """
    cache = Path(cache_dir)
    target = cache / "covtype.data.gz"
    if target.exists():
        if not target.is_file():
            raise ValueError(f"Cache path is not a file: {target}")
        if expected_sha256 and sha256_file(target) != expected_sha256.lower():
            raise ValueError(f"Cache SHA256 mismatch: {target}")
        return target

    cache.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".part", delete=False) as handle:
            temporary = Path(handle.name)
            with urlopen(SOURCE_URL, timeout=timeout) as response:
                shutil.copyfileobj(response, handle)
        if expected_sha256 and sha256_file(temporary) != expected_sha256.lower():
            raise ValueError("Downloaded file SHA256 mismatch")
        # Check gzip integrity here; load_raw performs full table validation.
        with gzip.open(temporary, "rb") as handle:
            while handle.read(1024 * 1024):
                pass
        temporary.replace(target)
        return target
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_features(features: np.ndarray) -> np.ndarray:
    """Reject invalid data without dropping, imputing, clipping, or scaling values."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != RAW_FEATURES or x.shape[0] == 0:
        raise ValueError(f"Features must be a nonempty (n, {RAW_FEATURES}) array")
    if not np.isfinite(x).all():
        raise ValueError("Features contain missing values, NaN, or infinity")
    if not np.equal(x, np.floor(x)).all():
        raise ValueError("Raw Covertype features must be integers")
    binary = x[:, NUMERIC_FEATURES:]
    if not np.isin(binary, [0, 1]).all():
        raise ValueError("Wilderness and soil indicators must be 0 or 1")
    if not (x[:, 10:14].sum(axis=1) == 1).all():
        raise ValueError("Each row must have exactly one active wilderness indicator")
    if not (x[:, 14:54].sum(axis=1) == 1).all():
        raise ValueError("Each row must have exactly one active soil indicator")
    return x


def load_raw(
    path: str | Path, *, expected_rows: int | None = EXPECTED_ROWS
) -> tuple[np.ndarray, np.ndarray]:
    """Read local .data/.csv or .gz files and return features and original labels.

    By default, check the full row count and all seven classes. Small test
    samples may explicitly pass expected_rows=None. Preserve duplicates and
    original order; do not skip headers or malformed rows.
    """
    source = Path(path)
    opener = gzip.open if source.suffix.lower() == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as handle:
        table = np.loadtxt(handle, delimiter=",", dtype=np.float64, ndmin=2)
    if table.ndim != 2 or table.shape[1] != RAW_FEATURES + 1 or table.shape[0] == 0:
        raise ValueError(f"Raw table must contain {RAW_FEATURES} feature columns and one label")
    if expected_rows is not None and table.shape[0] != expected_rows:
        raise ValueError(f"Found {table.shape[0]} rows; expected {expected_rows}")
    features = validate_features(table[:, :RAW_FEATURES])
    labels = table[:, RAW_FEATURES]
    valid_labels = np.arange(1, N_ACTIONS + 1)
    if not np.isin(labels, valid_labels).all():
        raise ValueError(f"Labels must be nonmissing integers in 1..{N_ACTIONS}")
    if expected_rows == EXPECTED_ROWS and not np.array_equal(
        np.unique(labels), valid_labels
    ):
        raise ValueError("The full Covertype dataset must contain all seven classes")
    return features, labels.astype(np.int64)


def fit_bin_edges(features: np.ndarray) -> np.ndarray:
    """Fit quantiles using features only and the configured bin count and method.

    Labels are not accepted. Preserve repeated boundaries and all configured
    output bins. Tied discrete values may produce unequal or empty bins.
    """
    x = validate_features(features)
    probabilities = np.arange(1, BINS_PER_FEATURE) / BINS_PER_FEATURE
    return np.quantile(
        x[:, :NUMERIC_FEATURES],
        probabilities,
        axis=0,
        method=PREPROCESSING_CONFIG["quantile_method"],
    ).T


def encode_features(features: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """Encode with the configured dimensions, bin count, and boundary rule.

    Do not refit boundaries. The current configuration allocates five columns
    per numeric feature and assigns boundary values to the right bin.
    Preserve the remaining 44 wilderness and soil indicators without scaling.
    """
    x = validate_features(features)
    edges = np.asarray(bin_edges, dtype=np.float64)
    edge_shape = (NUMERIC_FEATURES, BINS_PER_FEATURE - 1)
    if edges.shape != edge_shape or not np.isfinite(edges).all():
        raise ValueError(f"Bin boundaries must be a finite array of shape {edge_shape}")
    if (np.diff(edges, axis=1) < 0).any():
        raise ValueError("Bin boundaries must be nondecreasing for each feature")
    contexts = np.zeros((len(x), CONTEXT_DIM), dtype=np.uint8)
    rows = np.arange(len(x))
    for feature in range(NUMERIC_FEATURES):
        bins = np.searchsorted(
            edges[feature], x[:, feature], side=PREPROCESSING_CONFIG["bin_boundary_side"]
        )
        contexts[rows, feature * BINS_PER_FEATURE + bins] = 1
    contexts[:, NUMERIC_FEATURES * BINS_PER_FEATURE:] = x[:, NUMERIC_FEATURES:].astype(np.uint8)
    return contexts


def prepare_data(
    path: str | Path, *, expected_rows: int | None = EXPECTED_ROWS
) -> PreparedData:
    """Read, validate, fit, and transform in memory without saving or downloading.

    Fitting bins on all features without labels is this project's preprocessing
    convention. It does not train on future labels. Algorithms should convert
    each context to a PyTorch floating-point tensor; cached data stays binary.
    """
    source = Path(path)
    features, labels = load_raw(source, expected_rows=expected_rows)
    edges = fit_bin_edges(features)
    contexts = encode_features(features, edges)
    metadata = {
        "dataset": "UCI Covertype",
        "source_page": SOURCE_PAGE,
        "official_download_url": SOURCE_URL,
        "source_path": str(source.resolve()),
        "source_sha256": sha256_file(source),
        "preprocessing_version": PREPROCESSING_VERSION,
        "rows": len(labels),
        "raw_features": RAW_FEATURES,
        "context_dim": CONTEXT_DIM,
        "label_encoding": "original_1_to_7",
        "quantile_fit_scope": PREPROCESSING_CONFIG["quantile_fit_scope"],
        "quantile_method": PREPROCESSING_CONFIG["quantile_method"],
        "bin_boundary_side": PREPROCESSING_CONFIG["bin_boundary_side"],
        "bins_per_feature": BINS_PER_FEATURE,
        "duplicate_boundaries": "keep_all_edges_and_output_columns",
        "row_policy": "preserve_order_and_duplicates; reject_invalid_values",
        "is_full_dataset": expected_rows == EXPECTED_ROWS,
    }
    return PreparedData(contexts, labels, edges, metadata)


def save_prepared(
    data: PreparedData, path: str | Path = DATA_CONFIG["prepared_path"]
) -> Path:
    """Explicitly save contexts, labels, boundaries, and JSON metadata to .npz.

    Do not overwrite existing files. Store metadata as a string rather than
    an object array requiring pickle.
    """
    target = Path(path)
    if target.suffix.lower() != ".npz":
        raise ValueError("Prepared data files must have the .npz suffix")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        np.savez_compressed(
            handle,
            contexts=data.contexts,
            labels=data.labels,
            bin_edges=data.bin_edges,
            metadata=np.array(json.dumps(data.metadata, ensure_ascii=False)),
        )
    return target
