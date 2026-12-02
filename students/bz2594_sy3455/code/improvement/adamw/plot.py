"""Original NB2/NB3 versus AdamW, matching the other improvement figures.

    python plot.py
    python plot.py RESULTS_DIR OUTPUT.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from improvement.adamw.run import EVERY, HERE


def load_curves(folder, name, stream, seeds, T):
    """Require the requested seed files and the same time horizon for every line."""
    curves = []
    for seed in seeds:
        path = Path(folder) / f"{name}_{stream}_seed{seed}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing result: {path}")
        curve = np.load(path, allow_pickle=False)
        if curve.shape != (T // EVERY + 1,) or not np.isfinite(curve).all():
            raise ValueError(f"Expected a finite curve for T={T}: {path}")
        curves.append(curve)
    return np.stack(curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", nargs="?", type=Path, default=HERE / "results")
    parser.add_argument("output", nargs="?", type=Path, default=HERE / "adamw.png")
    parser.add_argument("--baseline-dir", type=Path, default=REPO / "reproduce" / "results")
    parser.add_argument("--T", type=int, default=2_500_000)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()
    if args.T <= 0 or args.T % EVERY or args.seeds <= 0 or args.seed_offset < 0:
        parser.error("T must be a positive multiple of 10000; seeds positive; seed-offset nonnegative")
    seeds = range(args.seed_offset, args.seed_offset + args.seeds)
    lines = [
        (args.baseline_dir, "nb2", "NB2", dict(color="black", ls="-")),
        (args.baseline_dir, "nb3", "NB3", dict(color="gray", ls="-")),
        (args.results_dir, "nb2_adamw", "NB2 AdamW", dict(color="black", ls="--")),
        (args.results_dir, "nb3_adamw", "NB3 AdamW", dict(color="gray", ls="--")),
    ]
    # Validate all inputs before creating or replacing a figure.
    means = {}
    for stream in ("stat", "nonstat"):
        for folder, name, _, _ in lines:
            means[stream, name] = load_curves(folder, name, stream, seeds, args.T).mean(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, stream in zip(axes, ("stat", "nonstat")):
        for _, name, label, style in lines:
            curve = means[stream, name]
            ax.plot(np.arange(len(curve)) * EVERY, curve, label=label, **style)
        ax.set_title("Stationary" if stream == "stat" else "Non-stationary")
        ax.set_xlabel("Time step")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Cumulated regret")
    axes[1].legend()
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print("saved", args.output)


if __name__ == "__main__":
    main()
