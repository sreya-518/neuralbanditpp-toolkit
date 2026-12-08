"""
Reproduce the main held-out experimental results.

Project:
LSTM-Enhanced NeuralBandit for Adaptive Trade
Execution in Limit Order Book Markets
"""

import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

load_dotenv(ROOT / ".env")

DATA = ROOT / "data" / "processed" / "aapl_2025"

REQUIRED_FILES = [
    "X_sequences.npy",
    "y_rewards.npy",
    "trading_dates.npy",
    "arrival_ns.npy",
    "train_idx.npy",
    "val_idx.npy",
    "test_idx.npy",
]


def run_notebook(filename):
    path = ROOT / filename

    print("\n" + "=" * 70, flush=True)
    print(f"Running: {filename}", flush=True)
    print("=" * 70, flush=True)

    notebook = nbformat.read(path, as_version=4)

    client = NotebookClient(
        notebook,
        timeout=None,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )

    client.execute()

    output_dir = ROOT / "results" / "executed_notebooks"
    output_dir.mkdir(parents=True, exist_ok=True)

    nbformat.write(notebook, output_dir / filename)

    print(f"Completed: {filename}", flush=True)


def main():
    missing = [
        filename
        for filename in REQUIRED_FILES
        if not (DATA / filename).exists()
    ]

    if missing:
        print("Required processed dataset is missing.")
        print(f"Expected directory: {DATA}")

        for filename in missing:
            print(f"  Missing: {filename}")

        print(
            "\nPrepare the dataset using the notebooks "
            "described in README.md."
        )

        sys.exit(1)

    run_notebook(
        "Final_Held_Out_Test_Evaluation_2025.ipynb"
    )

    print("\nMain experiment completed successfully.")
    print(
        "Results: results/final_held_out_2025/"
        "test_summary.csv"
    )


if __name__ == "__main__":
    main()
