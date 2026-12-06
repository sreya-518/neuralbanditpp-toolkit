"""Reproduce every table and figure of the paper with one command.

    python reproduce.py            # download the saved runs (~100 MB) and rebuild all tables and figures (~2 min)
    python reproduce.py --retrain  # retrain every run from scratch first (~35 h on a CPU), then rebuild

The tables and figures are written to results/runs/analysis/ and compared with the copies
in results/ that the paper uses.
"""
import argparse
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no windows; the notebooks save their figures to files

HERE = Path(__file__).resolve().parent
NOTEBOOKS = HERE / "notebooks"
RUNS = HERE / "results" / "runs"
RELEASE_URL = ("https://github.com/xiaruh/NeuralBanditOptimization/releases/download/"
               "v1.0/neuralbandit_runs.zip")


def download_runs():
    """Fetch the saved per-round rewards of all runs from the GitHub release."""
    if any(RUNS.glob("*/*/seed_*.npz")):
        print(f"Saved runs found in {RUNS}")
        return
    print(f"Downloading saved runs from {RELEASE_URL} ...")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "runs.zip"
        urllib.request.urlretrieve(RELEASE_URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        RUNS.parent.mkdir(parents=True, exist_ok=True)
        if RUNS.exists():
            shutil.rmtree(RUNS)
        shutil.move(str(Path(tmp) / "NeuralBandit_optimization_results"), str(RUNS))
    print(f"Saved runs unpacked into {RUNS}")


def run_notebook(name):
    """Run a notebook's code cells in order, as Jupyter's "Run all" would, printing their output."""
    import json
    print(f"\n===== {name} =====")
    cells = json.loads((NOTEBOOKS / name).read_text())["cells"]
    cwd = os.getcwd()
    os.chdir(NOTEBOOKS)  # the notebooks find the code and results relative to this folder
    try:
        namespace = {"__name__": "__main__"}
        for cell in cells:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), name, "exec"), namespace)
                # plain-text output instead of Jupyter's rich display, so no Jupyter install is needed
                namespace["display"] = lambda *objs, **kw: [print(o) for o in objs]
                namespace["Markdown"] = str
    finally:
        os.chdir(cwd)


def compare_with_paper():
    """Check the regenerated tables against the copies in results/ used in the paper."""
    out = RUNS / "analysis"
    tables = sorted((HERE / "results").glob("table*.csv"))
    same = [t.name for t in tables if (out / t.name).exists() and (out / t.name).read_bytes() == t.read_bytes()]
    print(f"\n{len(same)} of {len(tables)} tables identical to the paper's tables in results/.")
    for t in tables:
        if t.name not in same:
            print("  differs or missing:", t.name)
    print(f"Tables (CSV and LaTeX) and figures: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrain", action="store_true",
                        help="retrain all runs from scratch instead of downloading them (~35 h)")
    args = parser.parse_args()
    if args.retrain:
        for nb in ["01_reproduction.ipynb", "02_optimization.ipynb", "03_mechanism.ipynb"]:
            run_notebook(nb)
    else:
        download_runs()
    run_notebook("04_analysis.ipynb")
    compare_with_paper()
