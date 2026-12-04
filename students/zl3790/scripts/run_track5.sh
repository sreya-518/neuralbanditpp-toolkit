#!/usr/bin/env bash
# Use the project Python from Git Bash, WSL, or a native Unix shell.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ -n "${PYTHON:-}" ]]; then
    exec "$PYTHON" -B scripts/run_track5.py "$@"
fi
for candidate in python python.exe /mnt/c/Python315/python.exe /c/Python315/python.exe python3; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -B -c 'import numpy, torch, neuralbandit' >/dev/null 2>&1; then
        exec "$candidate" -B scripts/run_track5.py "$@"
    fi
done
echo 'No project Python found. Set PYTHON or use python scripts/run_track5.py.' >&2
exit 1
