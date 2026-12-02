#!/usr/bin/env python3
"""Prepare the official UCI Covertype data for a bounded NeuralBandit pilot.

Only training rows fit the 5-bin encoder. This disjoint 60/20/20 protocol is
deliberately different from the paper's looping-stream experiment.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.request
import zipfile

import numpy as np


SOURCE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "covtype/covtype.data.gz"
)
SOURCE_SHA256 = "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771"
SOURCE_BYTES = 11_240_707
N_ROWS = 581_012
SPLIT_SEED = 42
CONTINUOUS_NAMES = [
    "Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]
CLASS_NAMES = [
    "Spruce/Fir", "Lodgepole Pine", "Ponderosa Pine", "Cottonwood/Willow",
    "Aspen", "Douglas-fir", "Krummholz",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def obtain_source(cache_path: str | Path) -> Path:
    """Download when missing, and always reject bytes other than the pinned file."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        partial = cache_path.with_suffix(cache_path.suffix + ".partial")
        try:
            request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "NeuralBandit-course-project/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as target:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    target.write(chunk)
            observed = sha256_file(partial)
            if observed != SOURCE_SHA256:
                raise ValueError(f"Downloaded Covertype checksum mismatch: {observed}")
            partial.replace(cache_path)
        finally:
            if partial.exists():
                partial.unlink()
    observed = sha256_file(cache_path)
    if observed != SOURCE_SHA256:
        raise ValueError(f"Cached Covertype checksum mismatch: {observed}")
    if cache_path.stat().st_size != SOURCE_BYTES:
        raise ValueError("Unexpected source byte count")
    return cache_path


def encode_contexts(raw_features: np.ndarray, quantile_edges: np.ndarray) -> np.ndarray:
    """Return uint8 contexts; ten one-hot 5-bin blocks, then 44 source binaries.

    Edges are retained even when repeated. Ties go to the right bin, so a
    repeated edge can leave a bin empty without changing the 94-column schema.
    """
    if raw_features.ndim != 2 or raw_features.shape[1] != 54:
        raise ValueError("Expected 54 original features")
    if quantile_edges.shape != (10, 4):
        raise ValueError("Expected four interior edges for each of ten columns")
    encoded = np.zeros((len(raw_features), 94), dtype=np.uint8)
    row_ids = np.arange(len(raw_features))
    for feature in range(10):
        bins = np.searchsorted(quantile_edges[feature], raw_features[:, feature], side="right")
        encoded[row_ids, 5 * feature + bins] = 1
    encoded[:, 50:] = raw_features[:, 10:54]
    return encoded


def write_deterministic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Atomically write a compressed NPZ with fixed ZIP timestamps/member order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                member = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                member.compress_type = zipfile.ZIP_DEFLATED
                member.external_attr = 0o600 << 16
                archive.writestr(member, buffer.getvalue(), compresslevel=6)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_forest_prepared(path: str | Path) -> dict[str, np.ndarray]:
    """Load arrays without pickle; cast a context row to floating point in a learner."""
    with np.load(path, allow_pickle=False) as prepared:
        return {name: prepared[name] for name in prepared.files}


def prepare_forest(cache_path: str | Path, output_path: str | Path) -> dict:
    cache_path = obtain_source(cache_path)
    output_path = Path(output_path)
    with gzip.open(cache_path, "rt", encoding="ascii") as source:
        raw = np.loadtxt(source, delimiter=",", dtype=np.int32)
    if raw.shape != (N_ROWS, 55):
        raise ValueError(f"Unexpected raw shape: {raw.shape}")
    if not np.isin(raw[:, 10:54], [0, 1]).all():
        raise ValueError("Expected 44 binary source columns")
    if not np.isin(raw[:, 54], np.arange(1, 8)).all():
        raise ValueError("Expected cover classes 1 through 7")
    if not (raw[:, 10:14].sum(axis=1) == 1).all() or not (raw[:, 14:54].sum(axis=1) == 1).all():
        raise ValueError("Expected one wilderness and one soil indicator per row")

    # A row is assigned before any quantile is fitted or encoded.
    permutation = np.random.Generator(np.random.PCG64(SPLIT_SEED)).permutation(N_ROWS).astype(np.int32)
    train_end = int(N_ROWS * 0.6)
    validation_end = train_end + int(N_ROWS * 0.2)
    indices = {
        "train": permutation[:train_end],
        "validation": permutation[train_end:validation_end],
        "test": permutation[validation_end:],
    }
    # np.quantile axis=0 gives 4 x 10; stored shape is 10 x 4.
    edges = np.quantile(raw[indices["train"], :10], [0.2, 0.4, 0.6, 0.8], axis=0, method="linear").T
    encoded = encode_contexts(raw[:, :54], edges)
    targets = (raw[:, 54] - 1).astype(np.uint8)
    arrays = {"quantile_edges": edges}
    for split, rows in indices.items():
        arrays[f"X_{split}"] = encoded[rows]
        arrays[f"y_{split}"] = targets[rows]
        arrays[f"row_index_{split}"] = rows
    if not np.array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(N_ROWS)):
        raise AssertionError("Splits must be exhaustive and row-disjoint")
    if not (encoded[:, :50].reshape(N_ROWS, 10, 5).sum(axis=2) == 1).all():
        raise AssertionError("Each continuous feature needs exactly one active bin")
    write_deterministic_npz(output_path, arrays)

    train_X = arrays["X_train"]
    feature_audit = []
    for j, name in enumerate(CONTINUOUS_NAMES):
        feature_audit.append({
            "name": name,
            "interior_edges": edges[j].tolist(),
            "unique_edge_count": int(len(np.unique(edges[j]))),
            "duplicate_edge_count": int(4 - len(np.unique(edges[j]))),
            "train_bin_counts": train_X[:, j * 5:(j + 1) * 5].sum(axis=0).tolist(),
        })
    manifest = {
        "dataset": "UCI Covertype",
        "citation": "Blackard, J. (1998). Covertype [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C50K5N",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "landing_page": "https://archive.ics.uci.edu/dataset/31/covertype",
        "source_url": SOURCE_URL,
        "source_sha256": SOURCE_SHA256,
        "source_bytes": SOURCE_BYTES,
        "source_rows": N_ROWS,
        "source_features": 54,
        "prepared_features": 94,
        "actions": 7,
        "class_mapping": {str(i): {"original_class": i + 1, "name": name} for i, name in enumerate(CLASS_NAMES)},
        "split": {
            "seed": SPLIT_SEED,
            "rng": "numpy.random.Generator(PCG64(42)).permutation(581012)",
            "method": "First floor(0.6*N) training, next floor(0.2*N) validation, remaining test",
            "sizes": {split: len(rows) for split, rows in indices.items()},
            "row_disjoint": True,
            "all_source_rows_used": True,
            "scope": "Row-disjoint random holdout; this is not a spatial holdout or a unique-encoded-context holdout.",
        },
        "encoding": {
            "continuous": "Ten source columns; four training-only 20/40/60/80 percentile edges; five one-hot bins each",
            "quantile_method": "numpy.quantile(method='linear')",
            "ties": "searchsorted(side='right'); retain duplicate edges and all five columns",
            "binary": "Preserve source columns 10:54 (four wilderness and forty soil indicators)",
            "features": feature_audit,
        },
        "paper": "https://arxiv.org/html/1409.8191v1",
        "protocol_status": "Bounded Stage 2 pilot preparation, not the paper's full ten-run looping/drift replication",
        "test_outcome_metrics_computed": False,
        "numpy_version": np.__version__,
        "prepared_file": output_path.name,
        "prepared_file_bytes": output_path.stat().st_size,
        "prepared_file_sha256": sha256_file(output_path),
        "arrays": {
            name: {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "sha256_c_order_bytes": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
            }
            for name, array in arrays.items()
        },
    }
    provenance_path = output_path.with_name("forest_provenance.json")
    provenance_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    package = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=package.parent / "cache" / "covtype.data.gz")
    parser.add_argument("--output", type=Path, default=package / "data" / "forest_prepared.npz")
    args = parser.parse_args()
    started = time.monotonic()
    manifest = prepare_forest(args.cache, args.output)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "counts": manifest["split"]["sizes"],
        "shape": [N_ROWS, 94],
        "bytes": manifest["prepared_file_bytes"],
        "sha256": manifest["prepared_file_sha256"],
        "seconds": round(time.monotonic() - started, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
