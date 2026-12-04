#!/usr/bin/env bash
# Run stationary first, then abrupt drift, using their Python configurations.
# Usage: bash scripts/run_all.sh [--resume|--check]
# Optional interpreter override: PYTHON=/path/to/python bash scripts/run_all.sh
set -euo pipefail

resume=false
check_only=false
case "${1:-}" in
    "") ;;
    --resume) resume=true; shift ;;
    --check) check_only=true; shift ;;
    -h|--help)
        echo "Usage: bash scripts/run_all.sh [--resume|--check]"
        echo "Run stationary, then abrupt drift. Stop if either experiment fails."
        echo "--resume continues existing runs and starts experiments not yet begun."
        echo "--check checks the interpreter and configuration without training."
        exit 0
        ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac
if (( $# > 0 )); then
    echo "Usage: bash scripts/run_all.sh [--resume|--check]" >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/.."

# Bash may use a different PATH from PowerShell. Reuse the Windows environment
# when running through WSL or Git Bash, instead of installing dependencies again.
probe='import numpy, torch, neuralbandit; from configs.stationary import CONFIG'
python_bin=""
if [[ -n "${PYTHON:-}" ]]; then
    python_bin="$PYTHON"
    if ! "$python_bin" -B -c "$probe"; then
        echo "The interpreter specified by PYTHON cannot import this project's dependencies." >&2
        exit 1
    fi
else
    candidates=(python python.exe /mnt/c/Python315/python.exe /c/Python315/python.exe C:/Python315/python.exe python3)
    for candidate in "${candidates[@]}"; do
        if command -v "$candidate" >/dev/null 2>&1; then
            if "$candidate" -B -c "$probe" >/dev/null 2>&1; then
                python_bin="$candidate"
                break
            fi
        fi
    done
    if [[ -z "$python_bin" ]]; then
        echo "No usable Python found with numpy, torch, and neuralbandit installed." >&2
        echo "Set PYTHON to the interpreter path visible to Bash, then retry." >&2
        exit 1
    fi
fi
echo "Using Python: $("$python_bin" -B -c 'import sys; print(sys.executable)')"

if [[ "$check_only" == true ]]; then
    "$python_bin" -B -c '
import importlib
for mode in ("stationary", "abrupt_drift"):
    config = importlib.import_module("configs." + mode).CONFIG
    experiment = config["experiment"]
    print(mode, "rounds=", experiment["rounds"], "seeds=", experiment["seeds"],
          "output=", experiment["output_dir"])
print("Check passed. No experiment started.")
'
    exit 0
fi

for mode in stationary abrupt_drift; do
    extra_args=()
    if [[ "$resume" == true ]]; then
        # Let Python resolve configured paths, including native Windows paths.
        # Only settings created by the resumable runner qualify for continuation.
        status="$("$python_bin" -B -c '
import importlib
from pathlib import Path
import sys
config = importlib.import_module("configs." + sys.argv[1]).CONFIG
settings = Path(config["experiment"]["output_dir"]) / "run_settings.json"
print("resume" if settings.is_file() else "new")
' "$mode")"
        # Native Windows Python may emit CRLF when invoked from Git Bash.
        status="${status//$'\r'/}"
        if [[ "$status" == resume ]]; then
            extra_args+=(--resume)
        fi
    fi

    echo "Starting experiment: $mode"
    "$python_bin" -B scripts/run_experiment.py --config "$mode" "${extra_args[@]}"
    echo "Finished experiment: $mode"
done

echo "Both experiments completed successfully."
