"""Reproduce the main result with one command.

    python reproduce_main.py            # full run (about 1.5-2 h on 4 CPU cores)
    python reproduce_main.py --quick    # short smoke test (a few minutes)

It runs the original NeuralBandit (NB2, the paper's Algorithm 1), NB2 without the
1/P weight, LinUCB and our DisCo+S on

  1. Forest Cover Type, stationary and with class rotation every 500k steps
     (2.5M steps, seeds 0-9), and
  2. RouterBench cost-aware LLM routing, four scenarios at lambda = 1
     (100k queries, seeds 0-4),

then writes the summary tables and figures to results_main/. The full set of tables,
ablations and figures in the paper is listed in README.md ("Reproduce every table").

RouterBench needs data/routerbench_0shot.pkl (see README.md, section 5). If the file is
missing, the routing part is skipped with a message and the Forest Cover part still runs.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results_main")
MAIN_ALGOS = ["LinUCB", "NB2", "NB2-noIPS", "DisCo+S"]


def run(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run([sys.executable] + cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short runs, 2 seeds")
    ap.add_argument("--synthetic", action="store_true", help="stand-in data, no download")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    extra = []
    if args.quick:
        extra.append("--quick")
    if args.synthetic:
        extra.append("--synthetic")
    if args.workers:
        extra += ["--workers", str(args.workers)]
    tag = ("quick" if args.quick else "full") + ("_synthetic" if args.synthetic else "")

    cov_out = os.path.join(OUT, "covtype")
    run(["scripts/run_covtype.py", "--algos"] + MAIN_ALGOS + ["--out", cov_out] + extra)
    run(["scripts/plot_covtype.py", "--tag", tag, "--out", cov_out])

    pkl = os.path.join(ROOT, "data", "routerbench_0shot.pkl")
    if args.synthetic or os.path.exists(pkl):
        rb_out = os.path.join(OUT, "router")
        run(["scripts/run_router.py", "--algos"] + MAIN_ALGOS + ["--out", rb_out] + extra)
        run(["scripts/plot_router.py", "--tag", tag, "--out", rb_out])
    else:
        print("\nSkipping RouterBench: %s not found (see README.md, section 5)." % pkl)

    print("\nDone. Summary tables: results_main/covtype/%s/summary.csv and "
          "results_main/router/%s/summary.csv" % (tag, tag))


if __name__ == "__main__":
    main()
