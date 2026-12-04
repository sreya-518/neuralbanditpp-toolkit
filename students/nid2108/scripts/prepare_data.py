"""Download Forest Cover Type from UCI, build the 94-feature binary dataset, and print a summary.

Usage:  python scripts/prepare_data.py [--rebuild]
"""

import argparse

import numpy as np

from nbandit.data import CLASS_NAMES, PROCESSED_PATH, load_covtype


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild", action="store_true", help="re-run preprocessing even if cached")
    args = p.parse_args()

    data = load_covtype(rebuild=args.rebuild)
    print(f"Saved/loaded: {PROCESSED_PATH}")
    print(f"rows={data.n}  features={data.d}  actions={data.k}  active/row={data.active.shape[1]}")
    counts = np.bincount(data.y, minlength=data.k)
    for c, (name, cnt) in enumerate(zip(CLASS_NAMES, counts)):
        print(f"  class {c} ({name:<18}) {cnt:>7}  {cnt / data.n:6.2%}")
    print(f"Majority-class accuracy (trivial policy): {counts.max() / data.n:.2%}")


if __name__ == "__main__":
    main()
