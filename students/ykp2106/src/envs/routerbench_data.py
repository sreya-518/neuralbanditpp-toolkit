"""RouterBench replay data: pinned download, safe pickle load, cleaning (EXTENSION X1-X4).

The RouterBench 0-shot file is a pickled pandas DataFrame from a third party, so it is
untrusted input. We list its globals with ``pickletools`` (never executing it), load it only
through an allowlisting unpickler, convert once to ``.npz`` + ``.jsonl`` and never unpickle again.
"""
from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import pickle
import pickletools
import re
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pandas is imported lazily
    import pandas

log = logging.getLogger(__name__)

REPO_ID = "withmartian/routerbench"
FILENAME = "routerbench_0shot.pkl"
REVISION: str = "784021482c3f320c6619ed4b3bb3b41a21424fcb"
SHA256: str = "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d"
# Exact (module, name) allowlist, written out literally: the 11 globals in the pinned real file
# plus what pandas 3.1.1 / numpy 2.4.6 emit when pickling a frame (numpy._core equivalents,
# pandas public aliases, string dtype). No prefix rules: pandas/numpy contain exec/unpickle gadgets.
ALLOWED_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset({
    ("builtins", "slice"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.numeric", "_frombuffer"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("pandas._libs.arrays", "__pyx_unpickle_NDArrayBacked"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas", "DataFrame"),
    ("pandas", "Index"),
    ("pandas", "RangeIndex"),
    ("pandas", "StringDtype"),
    ("pandas.arrays", "StringArray"),
})
MIN_CATEGORY_SIZE = 50
BINARIZE_AT = 0.5
DATA_DIR = Path("data")
ASCII_SHARE_MIN = 0.95


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_routerbench(data_dir: Path = DATA_DIR) -> Path:
    """Download the pinned RouterBench 0-shot pickle and verify its SHA-256."""
    from huggingface_hub import hf_hub_download

    target = Path(data_dir) / "raw" / "routerbench"
    target.mkdir(parents=True, exist_ok=True)
    local = target / FILENAME
    if local.exists() and _sha256_of(local) == SHA256:  # already downloaded and verified: no network
        return local
    path = Path(hf_hub_download(repo_id=REPO_ID, filename=FILENAME, repo_type="dataset",
                                revision=REVISION, local_dir=target))
    digest = _sha256_of(path)
    if digest != SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {SHA256}, got {digest}")
    return path


def scan_pickle_globals(path: Path) -> set[str]:
    """``module.name`` for every GLOBAL / STACK_GLOBAL opcode, found without executing the pickle."""
    found: set[str] = set()
    pushed: list = []   # recent stack-ish values; only strings matter for STACK_GLOBAL
    memo: dict[int, object] = {}
    n_memo = 0
    with open(path, "rb") as f:
        for op, arg, _ in pickletools.genops(f):
            name = op.name
            if name == "GLOBAL":
                found.add(str(arg).replace(" ", "."))
            elif name == "STACK_GLOBAL":
                mod, attr = pushed[-2:] if len(pushed) >= 2 else (None, None)
                found.add(f"{mod}.{attr}" if isinstance(mod, str) and isinstance(attr, str)
                          else "<unresolved>.<unresolved>")
                pushed.append(None)
            elif name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                pushed.append(arg)
            elif name == "MEMOIZE":
                memo[n_memo] = pushed[-1] if pushed else None
                n_memo += 1
            elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
                memo[int(arg)] = pushed[-1] if pushed else None
            elif name in ("BINGET", "LONG_BINGET", "GET"):
                pushed.append(memo.get(int(arg)))
            else:
                pushed.append(None)
            if len(pushed) > 8:
                del pushed[:-8]
    return found


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) not in ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(f"global '{module}.{name}' is not allowed")
        with warnings.catch_warnings():
            # the file was pickled under numpy 1.x and names numpy.core.*; numpy 2 aliases it
            warnings.filterwarnings("ignore", message="numpy.core", category=DeprecationWarning)
            return super().find_class(module, name)


def check_pickle_globals(path: Path) -> set[str]:
    """Scan (no execution) and raise ``pickle.UnpicklingError`` unless every global is allowlisted."""
    found = scan_pickle_globals(path)
    allowed = {f"{m}.{n}" for m, n in ALLOWED_PICKLE_GLOBALS}
    bad = sorted(g for g in found if g not in allowed)
    if bad:
        raise pickle.UnpicklingError(f"pickle {path} references disallowed globals: {bad}")
    return found


def safe_load_pickle(path: Path) -> "pandas.DataFrame":
    """Unpickle a DataFrame through the allowlisting unpickler."""
    import pandas as pd

    with open(path, "rb") as f:
        obj = _RestrictedUnpickler(f).load()
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"expected a DataFrame, got {type(obj).__name__}")
    return obj


def prompt_text(raw: str) -> str:
    """RouterBench stores prompts as ``str(list)``; join the items (dicts by ``content``)."""
    try:
        val = ast.literal_eval(raw)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return raw
    if not isinstance(val, list):
        return raw
    parts = []
    for item in val:
        if isinstance(item, dict) and "content" in item:
            parts.append(str(item["content"]))
        else:
            parts.append(item if isinstance(item, str) else str(item))
    return "\n".join(parts)


def category_of(eval_name: str) -> str:
    """Benchmark family of an ``eval_name`` (EXTENSION X4)."""
    return re.split(r"[-.]", eval_name)[0].lower()


def is_english(text: str) -> bool:
    """Heuristic (EXTENSION X4b): share of ASCII characters among non-whitespace >= 0.95."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return False
    return sum(c.isascii() for c in chars) / len(chars) >= ASCII_SHARE_MIN


@dataclass(frozen=True)
class RouterBenchData:
    sample_ids: tuple[str, ...]
    prompts: tuple[str, ...]
    category: np.ndarray        # int16 (n,)
    category_names: tuple[str, ...]
    models: tuple[str, ...]
    correct: np.ndarray         # uint8 (n, M)
    cost: np.ndarray            # float64 (n, M)


def clean_routerbench(df: "pandas.DataFrame") -> tuple[RouterBenchData, dict]:
    """Clean the raw frame. Order: NaN rows, binarize, non-English, small categories."""
    models = tuple(c for c in df.columns if f"{c}|total_cost" in df.columns)
    score_cols = list(models)
    cost_cols = [f"{m}|total_cost" for m in models]
    n_raw = len(df)

    keep = ~df[score_cols + cost_cols].isna().any(axis=1).to_numpy()
    df = df.loc[keep].reset_index(drop=True)
    n_nan = n_raw - len(df)

    scores = df[score_cols].to_numpy(dtype=np.float64)
    n_nonbinary = int(((scores != 0.0) & (scores != 1.0)).sum())
    correct = (scores >= BINARIZE_AT).astype(np.uint8)
    cost = df[cost_cols].to_numpy(dtype=np.float64)
    prompts = [prompt_text(str(p)) for p in df["prompt"]]
    cats = [category_of(str(e)) for e in df["eval_name"]]
    sids = [str(s) for s in df["sample_id"]]

    eng = np.array([is_english(p) for p in prompts], dtype=bool)
    n_non_english = int((~eng).sum())
    idx = np.nonzero(eng)[0]
    cats = [cats[i] for i in idx]

    counts: dict[str, int] = {}
    for c in cats:
        counts[c] = counts.get(c, 0) + 1
    dropped = {c: n for c, n in sorted(counts.items()) if n < MIN_CATEGORY_SIZE}
    kept = sorted(c for c in counts if c not in dropped)
    idx = np.array([i for i, c in zip(idx, cats) if c not in dropped], dtype=np.int64)
    cats = [c for c in cats if c not in dropped]
    cat_index = {c: j for j, c in enumerate(kept)}

    data = RouterBenchData(
        sample_ids=tuple(sids[i] for i in idx),
        prompts=tuple(prompts[i] for i in idx),
        category=np.array([cat_index[c] for c in cats], dtype=np.int16),
        category_names=tuple(kept),
        models=models,
        correct=correct[idx].reshape(len(idx), len(models)),
        cost=cost[idx].reshape(len(idx), len(models)),
    )
    report = {
        "n_raw": n_raw,
        "n_nan_dropped": n_nan,
        "n_nonbinary_scores": n_nonbinary,
        "n_non_english_dropped": n_non_english,
        "categories_dropped": dropped,
        "n_final": len(idx),
        "per_category_counts": {c: counts[c] for c in kept},
    }
    return data, report


def _atomic_write(path: Path, write) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")  # unique per writer
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _cache_stamp() -> str:
    """Everything the cleaned cache depends on besides the code (X1-X4): bump any of these and it rebuilds."""
    return json.dumps({"revision": REVISION, "sha256": SHA256, "binarize_at": BINARIZE_AT,
                       "min_category_size": MIN_CATEGORY_SIZE}, sort_keys=True)


def _cache_is_current(proc: Path) -> bool:
    npz = proc / "routerbench.npz"
    if not npz.exists():
        return False
    with np.load(npz, allow_pickle=False) as z:
        return "cache_stamp" in z.files and str(z["cache_stamp"]) == _cache_stamp()


def _read_cache(proc: Path) -> RouterBenchData:
    with np.load(proc / "routerbench.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in ("category", "category_names", "models", "correct", "cost")}
    sids, prompts = [], []
    with open(proc / "routerbench_prompts.jsonl", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            sids.append(rec["sample_id"])
            prompts.append(rec["prompt"])
    return RouterBenchData(
        sample_ids=tuple(sids), prompts=tuple(prompts), category=arrays["category"],
        category_names=tuple(str(s) for s in arrays["category_names"]),
        models=tuple(str(s) for s in arrays["models"]), correct=arrays["correct"], cost=arrays["cost"])


def load_routerbench(data_dir: Path = DATA_DIR) -> RouterBenchData:
    """Download, scan, safe-load, clean and cache RouterBench; later calls read only the cache."""
    proc = Path(data_dir) / "processed"
    if _cache_is_current(proc):
        return _read_cache(proc)
    path = download_routerbench(data_dir)
    globs = sorted(check_pickle_globals(path))  # enforce before any unpickling
    log.info("RouterBench pickle globals (%d): %s", len(globs), globs)
    df = safe_load_pickle(path)
    data, report = clean_routerbench(df)
    report["pickle_globals"] = globs
    proc.mkdir(parents=True, exist_ok=True)
    _atomic_write(proc / "routerbench_prompts.jsonl", lambda f: f.write(
        "".join(json.dumps({"sample_id": s, "prompt": p}, ensure_ascii=False) + "\n"
                for s, p in zip(data.sample_ids, data.prompts)).encode("utf-8")))
    _atomic_write(proc / "routerbench_clean_report.json",
                  lambda f: f.write(json.dumps(report, indent=2).encode("utf-8")))
    # The npz is the cache marker, so it goes last.
    _atomic_write(proc / "routerbench.npz", lambda f: np.savez_compressed(
        f, category=data.category, category_names=np.array(data.category_names, dtype=str),
        models=np.array(data.models, dtype=str), correct=data.correct, cost=data.cost,
        cache_stamp=np.array(_cache_stamp())))
    return data
