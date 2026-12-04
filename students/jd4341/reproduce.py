"""Reproduce every experiment of a profile, skipping finished runs.

    python reproduce.py --profile smoke|dev|ablation|scenarios|more_seeds|main|full
    python reproduce.py --figures-only

Only `--profile main` and `--figures-only` rebuild figures, tables, paper numbers, and the README.
Every other profile stops after its runs and prints where its results are.

Profiles that need tuned hyperparameters first run the tuning grids on the tuning seeds and stop unless
configs/base.yaml holds exactly the values the selection rules pick (docs/DEVIATIONS.md, entries 8, 15–17, and 40).
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from nb import algos  # noqa: E402
from nb.run import RESULTS, profile_jobs, read_config, run_jobs, tuning_jobs, tuning_selection  # noqa: E402


def check_tuned(base):
    """Write results/tuning/selection.json; stop if configs/base.yaml disagrees with it."""
    selection = tuning_selection(base)
    tuned = {algo for spec in base["tuning"].values() for algo in spec["grids"]}
    if set(selection) != tuned:
        sys.exit(f"tuning runs are missing for {sorted(tuned - set(selection))}")
    with open(RESULTS / "tuning" / "selection.json", "w") as f:
        json.dump({algo: {"selected": params, "summary": summary}
                   for algo, (params, summary) in selection.items()}, f, indent=2)
    problems = []
    for algo, (params, _) in selection.items():
        section = algos.SECTION[algo]
        for key, value in params.items():
            if base[section][key] != value:
                problems.append(f"  {section}.{key}: configs/base.yaml has {base[section][key]}, "
                                f"the tuning selects {value}")
    if problems:
        sys.exit("configs/base.yaml does not match results/tuning/selection.json:\n" + "\n".join(problems))


def build_outputs():
    for script in ("make_figures.py", "make_tables.py"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True)
    for profile in ("dev", "main", "main10"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_c1.py"), profile], check=True)
    for script in ("ablations.py", "scenarios.py", "paper_numbers.py", "update_readme.py"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--profile", choices=["smoke", "dev", "ablation", "scenarios", "more_seeds", "main", "full"])
    group.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    if args.figures_only:
        build_outputs()
        return
    base = read_config("base")
    cfg = read_config(args.profile)
    if cfg["run_tuning"]:
        run_jobs(tuning_jobs(base), cfg["workers"])
        check_tuned(base)
    run_jobs(profile_jobs(args.profile, base), cfg["workers"])
    if args.profile == "main":
        build_outputs()
        return
    print(f"Results are under {RESULTS / args.profile}/"
          + (f" and {RESULTS / 'tuning'}/" if cfg["run_tuning"] else ""))


if __name__ == "__main__":
    main()
