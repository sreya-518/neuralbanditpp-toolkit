#!/usr/bin/env bash
# Run every experiment in the paper, in priority order. Resumable: completed runs are skipped.
#
#   scripts/run_all.sh                         # full sweep (~36 CPU-h, ~4.5 h wall on 8 cores)
#   HORIZON=3000 OUT=/tmp/smoke scripts/run_all.sh   # fast end-to-end smoke test
#   ONLY=exp1_reproduction scripts/run_all.sh  # a single experiment
#
# Env: PYTHON (default: python), WORKERS (default: 8), HORIZON, DRIFT_EVERY, OUT (default: results), ONLY.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python}
WORKERS=${WORKERS:-8}
OUT=${OUT:-results}
EXTRA=(--workers "$WORKERS" --out "$OUT")
[[ -n "${HORIZON:-}" ]] && EXTRA+=(--horizon "$HORIZON")
[[ -n "${DRIFT_EVERY:-}" ]] && EXTRA+=(--drift-every "$DRIFT_EVERY")

EXPERIMENTS=(exp1_reproduction exp2_original_vs_pp exp3_leave_one_out exp4_importance_weighting exp5_single_vs_committee exp2b_pp_no_schedule)
[[ -n "${ONLY:-}" ]] && EXPERIMENTS=("$ONLY")
status=0

for e in "${EXPERIMENTS[@]}"; do
  echo "=== $e  ($(date)) ==="
  "$PY" scripts/run_experiment.py "configs/experiments/$e.yaml" "${EXTRA[@]}" || status=1
done

# Experiment 5, stage 2: best standalone NB1++ cell at 10 seeds (needs the stage-1 screen).
if [[ -z "${ONLY:-}" || "${ONLY:-}" == exp5* ]]; then
  echo "=== exp5b_best_single  ($(date)) ==="
  if "$PY" scripts/select_exp5_best.py --results "$OUT"; then
    "$PY" scripts/run_experiment.py configs/experiments/exp5b_best_single.yaml "${EXTRA[@]}" || status=1
  else
    status=1
  fi
fi

# Experiment 6 (drift recovery) needs no runs: analysis/make_figures.py reads the *_drift results.
echo "=== all done ($(date)), status $status ==="
exit $status
