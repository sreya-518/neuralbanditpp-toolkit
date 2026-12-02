"""One command for the results in the paper.

    python reproduce.py            # rebuild every table and figure from the included run logs (about a minute)
    python reproduce.py --rerun    # delete the logs and rerun all 860 experiments first (about 3-4 CPU hours)

Needs Python with requirements.txt installed and, for --rerun, a C++17 compiler (`c++`, or set CXX).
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
    parser.add_argument("--rerun", action="store_true", help="delete the included logs and rerun every experiment")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for protocol in PROTOCOLS:
        if args.rerun:
            shutil.rmtree(protocol.parent / "runs", ignore_errors=True)
        step(ROOT / "study" / "run.py", protocol, "--workers", args.workers)   # skips runs whose log exists
        step(ROOT / "study" / "analyze.py", protocol)
    step(ROOT / "study" / "routing" / "ceiling.py")
    step(ROOT / "study" / "figures.py")
    rows = {(r["method"], r["condition"]): r for r in csv.DictReader(open(ROOT / "study/forest/results/summary.csv"))}
    print("\nForest Cover Type, 10 seeds (paper Table 2)")
    print(f"{'method':14s} {'stationary acc':>16s} {'cyclic acc':>14s} {'after shift':>14s}")
    for method in ["Banditron", "LinUCB", "NB2-literal", "NB3-literal", "NB2", "NB3", "Tracking"]:
        s, c = rows[(method, "stationary")], rows[(method, "cyclic")]
        cell = lambda r, k: f"{100 * float(r[k]):.2f} ± {100 * float(r[k + '_sd']):.2f}"
        print(f"{method:14s} {cell(s, 'final'):>16s} {cell(c, 'final'):>14s} {cell(c, 'after_shift'):>14s}")
    print("\nAll tables: study/*/results/summary.csv and paired.csv; figures: paper/*.pdf")


if __name__ == "__main__":
    main()
