"""one command for the main result: python reproduce.py [n_workers]

reruns neuralbandit3 with and without the change-point reset on r0, the original paper's drift
protocol (1.5m rounds, every label shifted at 500k and at 1m), seeds 0-4, and prints the two
rows of the results table they belong to next to the reported values. 10 runs. the first call
downloads forest cover type (through scikit-learn) and encodes it into data/.

  python reproduce.py tables     every table and figure of the paper from the tracked results/, seconds
  python reproduce.py all [n]    all 340 runs from scratch, then the tables and figures, several hours

needs no install and runs from any directory: this file puts the folder and scripts/ on the path.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent
## the scripts import each other by bare name (run_extra imports run_matrix) and nbpp as a package
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

## run_matrix first: it pins one numpy thread per worker, which has to happen before numpy loads
import run_matrix
import pandas as pd

MAIN = ["nb3", "nb3 +reset"]
## results/table.md: regret area (k) | adaptation time (k rounds), mean ± sample std over seeds 0-4
REPORTED = {"nb3": "39.3 ± 3.5 | 241.5 ± 61.0", "nb3 +reset": "32.8 ± 0.4 | 173.1 ± 19.1"}


def main_result(workers):
    run_matrix.data()
    jobs = [(v, "r0", seed) for v in MAIN for seed in range(5)]
    rows = []
    with Pool(workers) as pool:
        for row, _ in pool.imap_unordered(run_matrix.one, jobs):
            rows.append(row)
            print(f"[{len(rows)}/{len(jobs)}] {row['variant']:10s} seed {row['seed']}  "
                  f"regret area {row['post_drift_regret_area'] / 1e3:.1f}k  "
                  f"adaptation {row['adaptation_time'] / 1e3:.1f}k rounds", flush=True)
    df = pd.DataFrame(rows)
    print("\nr0, mean ± sample std over 5 seeds")
    print("post-drift regret area (thousands of lost rewards) | adaptation time (thousands of rounds)")
    for v in MAIN:
        g = df[df.variant == v]
        area, adapt = g.post_drift_regret_area / 1e3, g.adaptation_time / 1e3
        print(f"  {v:10s}  {area.mean():.1f} ± {area.std(ddof=1):.1f} | {adapt.mean():.1f} ± {adapt.std(ddof=1):.1f}"
              f"    reported: {REPORTED[v]}")


def everything(workers):
    import make_figures
    import run_extra
    import saturation

    ## run_extra skips the runs already in its csv, so the three side tables have to start empty
    for name in ("sweep", "nb1", "ablation"):
        (ROOT / f"results/{name}.csv").unlink(missing_ok=True)
    run_matrix.main(workers)  # rewrites results/summary.csv with seeds 0-2
    for mode in ("seeds", "repro", "single", "nb1", "sweep", "ablate"):
        run_extra.main(mode, workers)
    saturation.main()
    make_figures.main()


if __name__ == "__main__":
    args = sys.argv[1:]
    workers = int(args.pop()) if args and args[-1].isdigit() else 8
    mode = args[0] if args else "main"
    if mode == "main":
        main_result(workers)
    elif mode == "tables":
        import make_figures

        make_figures.main()
    elif mode == "all":
        everything(workers)
    else:
        raise SystemExit(__doc__)
