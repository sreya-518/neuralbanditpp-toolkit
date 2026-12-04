"""Prepare Covertype from a local file or an explicitly requested download.

Run from the project root after installing the project:
    python -B scripts/prepare_data.py --download
    python -B scripts/prepare_data.py --source data/raw/covtype.data.gz

Importing this script does not download, preprocess, or save data.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# configs/ belongs to the research workspace, outside the installed src package.
# This also supports direct execution as `python scripts/prepare_data.py`.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.stationary import CONFIG


def project_path(value: str | Path) -> Path:
    """Resolve relative paths against the project root, regardless of cwd."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def build_parser() -> argparse.ArgumentParser:
    """Define an explicit choice between local input and downloading."""
    parser = argparse.ArgumentParser(
        description="Validate Covertype and save its binary context encoding."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--source", type=Path,
        help="Local headerless raw file (.data, .csv, or .gz); never downloads.",
    )
    source.add_argument(
        "--download", action="store_true",
        help="Download the official raw file, or reuse its existing cache.",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/raw"),
        help="Download cache directory (default: data/raw).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(CONFIG["data"]["prepared_path"]),
        help="Output .npz path (default: configured data.prepared_path).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Coordinate existing data helpers; do not duplicate preprocessing logic."""
    parser = build_parser()
    args = parser.parse_args(argv)
    output = project_path(args.output)
    if output.suffix.lower() != ".npz":
        parser.error("--output must have the .npz suffix")
    if output.exists():
        parser.error(f"Output already exists; choose another --output: {output}")
    if args.source is not None:
        source = project_path(args.source)
        if not source.is_file():
            parser.error(f"Local source file does not exist: {source}")
    else:
        source = None

    # Delay importing the installed package until arguments have been checked.
    # In particular, --help does not require NumPy or perform any data operations.
    from neuralbandit.data.covertype import download_raw, prepare_data, save_prepared

    if args.download:
        cache = project_path(args.cache_dir)
        print(f"Downloading or reusing cached raw data in: {cache}", flush=True)
        source = download_raw(cache)

    print(f"Reading and preprocessing: {source}", flush=True)
    data = prepare_data(source, expected_rows=CONFIG["data"]["expected_rows"])
    saved = save_prepared(data, output)

    print(f"Rows: {len(data.labels):,}")
    print(f"Contexts: shape={data.contexts.shape}, dtype={data.contexts.dtype}")
    print(f"Labels: original 1..{CONFIG['data']['n_actions']} (environment only)")
    print(f"Bin boundaries: {data.bin_edges.shape}")
    print(f"Raw file SHA256: {data.metadata['source_sha256']}")
    print(f"Prepared data saved to: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
