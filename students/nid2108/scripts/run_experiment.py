"""Run an experiment config.

Usage:
    python scripts/run_experiment.py experiments/stationary.yaml [--workers 14] [--overwrite]
    python scripts/run_experiment.py experiments/stationary.yaml --T 50000 --seeds 1 --name smoke
"""

import argparse

from nbandit.runner import load_config, run_experiment


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--T", type=int, default=None, help="override stream length (for quick checks)")
    p.add_argument("--seeds", type=int, default=None, help="override: use seeds 0..n-1")
    p.add_argument("--name", default=None, help="override experiment name (output folder)")
    p.add_argument("--only", nargs="*", default=None, help="run only these algorithm labels")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.T is not None:
        cfg["stream"]["T"] = args.T
    if args.seeds is not None:
        cfg["seeds"] = list(range(args.seeds))
    if args.name is not None:
        cfg["name"] = args.name
    if args.only:
        cfg["algos"] = [a for a in cfg["algos"] if a["label"] in args.only]
    run_experiment(cfg, workers=args.workers, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
