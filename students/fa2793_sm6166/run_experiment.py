import json
import os
import argparse
from pathlib import Path
from IPython.core.interactiveshell import InteractiveShell

parser = argparse.ArgumentParser()
parser.add_argument(
    "--mode",
    choices=["FAST", "PAPER_LITE"],
    default="PAPER_LITE"
)
args = parser.parse_args()

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

notebook = ROOT / "Notebooks/02_RegimeLibrary.ipynb"
output = ROOT / "generated_results" / args.mode
output.mkdir(parents=True, exist_ok=True)

nb = json.loads(notebook.read_text())
shell = InteractiveShell.instance()

for i, cell in enumerate(nb["cells"], 1):
    if cell["cell_type"] != "code":
        continue

    if i > 24:
        break

    if i == 2:
        continue

    source = "".join(cell["source"])

    source = source.replace(
        'MODE   = "PAPER_LITE"',
        f'MODE   = "{args.mode}"'
    )

    source = source.replace(
        'Path("/content/drive/MyDrive/nb_ext/results_ext_v2")',
        f'Path({str(output)!r})'
    )

    print(f"Executing cell {i}", flush=True)
    result = shell.run_cell(source)

    if not result.success:
        raise RuntimeError(f"Notebook cell {i} failed")

print("Main experiment completed.")
print("Results directory:", output)
