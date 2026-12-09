"""One command for the results in the paper.

    python reproduce.py            # print the paper's main table from the stored result summaries (seconds)
    python reproduce.py --rerun    # rerun all 860 experiments, then rebuild every table and figure (about 3-4 CPU hours)

The per-run window logs (study/*/runs/) are not stored in this folder to keep it small; the
summaries computed from them are (study/*/results/). --rerun regenerates the logs, the summaries
and the figures. It needs a C++17 compiler (`c++`, or set CXX).
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROTOCOLS = [ROOT / "study" / "forest" / "protocol.json", ROOT / "study" / "routing" / "protocol.json"]


def step(*args):
    print("+", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rerun", action="store_true", help="regenerate every run log, table and figure")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    have_logs = all(any((p.parent / "runs").glob("*.csv.gz")) for p in PROTOCOLS)
    if args.rerun:
        for protocol in PROTOCOLS:
            shutil.rmtree(protocol.parent / "runs", ignore_errors=True)
            step(ROOT / "study" / "run.py", protocol, "--workers", args.workers)
    if args.rerun or have_logs:
        for protocol in PROTOCOLS:
            step(ROOT / "study" / "analyze.py", protocol)
        step(ROOT / "study" / "figures.py")
    else:
        print("Run logs are not stored here; printing the stored summaries. Use --rerun to regenerate everything.")
    step(ROOT / "study" / "routing" / "ceiling.py")
    rows = {(r["method"], r["condition"]): r for r in csv.DictReader(open(ROOT / "study/forest/results/summary.csv"))}
    print("\nForest Cover Type, 10 seeds (paper Table 2)")
    print(f"{'method':14s} {'stationary acc':>16s} {'cyclic acc':>14s} {'after shift':>14s}")
    for method in ["Banditron", "LinUCB", "NB2-literal", "NB3-literal", "NB2", "NB3", "Tracking"]:
        s, c = rows[(method, "stationary")], rows[(method, "cyclic")]
        cell = lambda r, k: f"{100 * float(r[k]):.2f} ± {100 * float(r[k + '_sd']):.2f}"
        print(f"{method:14s} {cell(s, 'final'):>16s} {cell(c, 'final'):>14s} {cell(c, 'after_shift'):>14s}")
    print("\nAll tables: study/*/results/summary.csv, paired.csv and by_run.csv; figures: paper/*.pdf")


if __name__ == "__main__":
    main()
