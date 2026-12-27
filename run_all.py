"""Run the whole study with one command.

    python run_all.py            # full study: all datasets, 5 seeds, 100,000 steps (many hours)
    python run_all.py --quick    # small end-to-end test on the digits dataset (minutes)
    python run_all.py --dry-run  # only print the commands

Steps: (1) NeuralBandit conditions, (2) baselines, (3) no-drift control, (4) summary of the
control, (5) analysis reports (one per dataset; needs Quarto, R and LaTeX).
Finished runs are skipped, so an interrupted run can simply be started again.
Optional: --forgetting adds the experimental forgetting variants.
"""
import argparse
import os
import shutil
import subprocess
import sys

QMD = "NeuralBandit_Metric_Mapping.qmd"


def main():
    parser = argparse.ArgumentParser(description="Run the whole NeuralBandit study")
    parser.add_argument("--quick", action="store_true",
                        help="small test: digits dataset, 20,000 steps, 2 seeds, 3 NeuralBandit conditions")
    parser.add_argument("--datasets", nargs="*", default=None, help="default: covertype mnist shuttle")
    parser.add_argument("--forgetting", action="store_true", help="also run the forgetting variants")
    parser.add_argument("--skip-reports", action="store_true", help="do not render the analysis reports")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    opts = parser.parse_args()

    if opts.quick:
        datasets = opts.datasets or ["digits"]
        common = ["--steps", "20000", "--seeds", "123,124"]
        conditions = ["--conditions", "sigmoid_default,tanh,tanh_gm_0.01"]
    else:
        datasets = opts.datasets or ["covertype", "mnist", "shuttle"]
        common, conditions = [], []

    py = sys.executable
    commands = [
        ([py, "run_experiments.py", *datasets, *common, *conditions], {}),
        ([py, "run_experiments.py", "--baselines", *datasets, *common], {}),
        ([py, "run_experiments.py", "--stationary", *datasets, *common, *conditions], {}),
    ]
    if opts.forgetting:
        commands.append(([py, "run_experiments.py", "--forgetting", *datasets, *common], {}))
    commands.append(([py, "stationary_summary.py"], {}))

    if not opts.skip_reports:
        if shutil.which("quarto") or opts.dry_run:
            for dataset in datasets:
                commands.append((["quarto", "render", QMD, "--output", f"report_{dataset}.pdf"],
                                 {"NB_DATASET": dataset}))
        else:
            print("Quarto was not found: skipping the analysis reports "
                  "(install Quarto, R and LaTeX and render the reports by hand, see README).")

    for command, extra_env in commands:
        shown = " ".join(command)
        prefix = "".join(f"{k}={v} " for k, v in extra_env.items())
        print(f"\n$ {prefix}{shown}", flush=True)
        if opts.dry_run:
            continue
        result = subprocess.run(command, env=dict(os.environ, **extra_env))
        if result.returncode != 0:
            sys.exit(f"Step failed (exit code {result.returncode}): {shown}")

    print("\nDone. Results: results/, results_stationary/, analysis/, figures/, report_*.pdf")


if __name__ == "__main__":
    main()
