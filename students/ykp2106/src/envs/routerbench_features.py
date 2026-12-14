"""RouterBench routing context: MiniLM embedding -> PCA -> equal-frequency bins + category (EXTENSION X8).

The context is binary, like the paper's Cover Type encoding, so the unchanged ``original/`` networks
can consume it: PCA to 32 dims, min-max to [0, 1], 5 equal-frequency one-hot bins per dim, then the
one-hot task category.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src.envs.covertype import equal_frequency_onehot
from src.envs.routerbench_data import DATA_DIR, RouterBenchData, load_routerbench

log = logging.getLogger(__name__)

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_REVISION: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
N_PCA = 32
N_BINS = 5
KINDS = ("embed+cat", "cat")


def _atomic_write(path: Path, write) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")  # unique per writer
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def prompts_sha256(prompts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for p in prompts:
        b = p.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def embed_prompts(prompts: Sequence[str], batch_size: int = 128,
                  data_dir: Path = DATA_DIR) -> np.ndarray:
    """L2-normalised MiniLM embeddings (float32, n x 384), cached keyed by the prompts' SHA-256."""
    proc = Path(data_dir) / "processed"
    npy, key = proc / "routerbench_minilm.npy", proc / "routerbench_minilm.sha256"
    digest = hashlib.sha256(f"{prompts_sha256(prompts)}|{EMBED_MODEL}@{EMBED_REVISION}".encode()).hexdigest()
    if npy.exists() and key.exists() and key.read_text().strip() == digest:
        emb = np.load(npy, allow_pickle=False)
        if emb.shape[0] == len(prompts):
            return emb
    from sentence_transformers import SentenceTransformer

    # Weights are untrusted input: pinned revision, safetensors only, no remote code.
    model = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device="cpu",
                                trust_remote_code=False, model_kwargs={"use_safetensors": True})
    emb = model.encode(list(prompts), batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    proc.mkdir(parents=True, exist_ok=True)
    _atomic_write(npy, lambda f: np.save(f, emb))
    _atomic_write(key, lambda f: f.write(digest.encode("ascii")))  # key last = cache marker
    return emb


def reduce_and_scale(emb: np.ndarray, n_components: int = N_PCA, seed: int = 0,
                     return_pca: bool = False):
    """PCA(random_state=seed) fit on all prompts (unsupervised), then per-column min-max to [0, 1]."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n_components, random_state=seed)
    z = pca.fit_transform(np.asarray(emb, dtype=np.float64))
    lo, hi = z.min(axis=0), z.max(axis=0)
    z = (z - lo) / np.where(hi > lo, hi - lo, 1.0)
    return (z, pca) if return_pca else z


def binarize_context(z: np.ndarray | None, category: np.ndarray,
                     n_categories: int) -> tuple[np.ndarray, np.ndarray]:
    """Binary context ``(X uint8 n x D, active int32 n x A)``; ``z=None`` is the category-only ablation."""
    category = np.asarray(category).astype(np.int64)
    n = len(category)
    cat = np.zeros((n, n_categories), dtype=np.uint8)
    cat[np.arange(n), category] = 1
    parts = []
    if z is not None:
        parts = [equal_frequency_onehot(z[:, j], N_BINS) for j in range(z.shape[1])]
    X = np.hstack(parts + [cat])
    active = np.stack([np.flatnonzero(r) for r in X]).astype(np.int32)
    return X, active


@dataclass(frozen=True)
class RoutingFeatures:
    X: np.ndarray
    active: np.ndarray
    dim: int
    kind: str


def features_key(data: RouterBenchData, kind: str, seed: int = 0) -> str:
    """Hash of everything the cached features depend on."""
    h = hashlib.sha256()
    h.update(json.dumps({"prompts": prompts_sha256(data.prompts), "kind": kind, "n_pca": N_PCA,
                         "n_bins": N_BINS, "seed": seed, "embed_model": EMBED_MODEL,
                         "embed_revision": EMBED_REVISION,
                         "category_names": list(data.category_names)}).encode("utf-8"))
    h.update(np.ascontiguousarray(data.category, dtype=np.int64).tobytes())
    return h.hexdigest()


def build_features(data: RouterBenchData, kind: str = "embed+cat",
                   data_dir: Path = DATA_DIR) -> RoutingFeatures:
    """Binary routing context for ``kind`` in {"embed+cat", "cat"}, cached as ``routerbench_features_<kind>.npz``."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    proc = Path(data_dir) / "processed"
    path = proc / f"routerbench_features_{kind}.npz"
    digest = features_key(data, kind)
    if path.exists():
        with np.load(path, allow_pickle=False) as c:
            if "cache_key" in c.files and str(c["cache_key"]) == digest:
                X, active = c["X"], c["active"]
                return RoutingFeatures(X, active, int(X.shape[1]), kind)
    n_cat = len(data.category_names)
    extra = {}
    if kind == "embed+cat":
        z, pca = reduce_and_scale(embed_prompts(data.prompts, data_dir=data_dir), return_pca=True)
        evr = pca.explained_variance_ratio_
        log.info("PCA %d comps explained variance %.4f", len(evr), evr.sum())
        extra["explained_variance_ratio"] = evr
    else:
        z = None
    X, active = binarize_context(z, data.category, n_cat)
    proc.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, lambda f: np.savez_compressed(
        f, X=X, active=active, cache_key=np.array(digest), **extra))
    return RoutingFeatures(X, active, int(X.shape[1]), kind)
