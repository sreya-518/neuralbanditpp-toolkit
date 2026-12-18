#!/usr/bin/env python3
"""Execute the existing research notebooks in clean kernels, without editing them."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = (
    "01_neural_bandit_reproduction.ipynb",
    "02_adamw_neural_bandit.ipynb",
)


def execute_notebook(source, output_dir):
    """Run every cell top to bottom with the same Python as this script."""
    notebook = nbformat.read(source, as_version=4)
    # Never use saved outputs as inputs; keep the checked-in notebooks intact.
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    destination = output_dir / source.name
    # Explicitly use the active interpreter, not a potentially unrelated kernel.
    with tempfile.TemporaryDirectory(prefix="neuralbandit-kernel-") as tmp:
        kernel_dir = Path(tmp) / "python3"
        kernel_dir.mkdir()
        (kernel_dir / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python (NeuralBandit)", "language": "python"
        }), encoding="utf-8")
        manager = KernelManager(kernel_name="python3", kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))

        def cell_start(cell, cell_index):
            if cell.cell_type == "code":
                title = next((line.strip("# ") for line in cell.source.splitlines()
                              if line.startswith("# ") and not line.startswith("# ===")), "code")
                print(f"  Cell {cell_index + 1}/{len(notebook.cells)}: {title}", flush=True)

        def cell_done(cell, cell_index, execute_reply):
            # Save progress after each cell, including error outputs if any.
            nbformat.write(notebook, destination)

        client = NotebookClient(notebook, km=manager, kernel_name="python3",
                                timeout=None, allow_errors=False,
                                resources={"metadata": {"path": str(output_dir)}},
                                on_cell_start=cell_start, on_cell_executed=cell_done)
        try:
            client.execute(cwd=str(output_dir))
        finally:
            nbformat.write(notebook, destination)
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
    print(f"Saved executed notebook: {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension-only", action="store_true", help="Run Notebook 02 only (all 12 optimizer conditions, including its own SGD controls).")
    parser.add_argument("--output-dir", type=Path, help="New output directory; must not already exist.")
    parser.add_argument("--allow-cpu", action="store_true", help="Permit CPU execution; full experiments may be extremely slow.")
    args = parser.parse_args()
    # Fail early rather than unintentionally start hours/days of CPU training.
    check = "import jax; print('JAX', jax.__version__, jax.devices()); "
    if not args.allow_cpu:
        check += "assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU not detected; install GPU JAX or explicitly pass --allow-cpu'"
    subprocess.run([sys.executable, "-c", check], check=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output_dir or ROOT / "runs" / stamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    with (output / "environment.txt").open("w", encoding="utf-8") as f:
        f.write(sys.version + "\n\n")
        f.flush()
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    os.environ.setdefault("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    for name in NOTEBOOKS[1:] if args.extension_only else NOTEBOOKS:
        print(f"\nExecuting {name}", flush=True)
        execute_notebook(ROOT / "notebooks" / name, output)
    print(f"\nCompleted. Fresh outputs: {output}", flush=True)


if __name__ == "__main__":
    main()
