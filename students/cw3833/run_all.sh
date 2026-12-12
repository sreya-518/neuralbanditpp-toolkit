#!/bin/bash
# Run all experiment suites from the repository root.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
W=${WORKERS:-2}
for c in validation_v2 main sensitivity reproduction cover_ablation reproduction_literal_ips matched_ips; do
  echo "Running $c"
  "${PYTHON:-python3}" -m src.experiment --config "configs/$c.json" --workers "$W"
done
