#!/usr/bin/env bash
# Reproduce the main result (seed 0): original NB2 vs NB2++ without the LR schedule, under drift.
#
#   bash reproduce_main.sh            # ~15 min on 2 CPU cores
#
# Downloads and encodes the data if needed, runs both models for 2.5M steps with labels rotating
# every 500k steps, then compares the final numbers with the committed results in results/.
# For the full set of experiments (all seeds, all tables and figures), see README section 4.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

[[ -f data/processed/covertype_94.npz ]] || "$PY" data/prepare_covertype.py

OUT=results_check
mkdir -p "$OUT"
echo "Running NB2 and NB2++ (no schedule) under drift, seed 0, in parallel (~15 min)..."
"$PY" run.py --config configs/nb2.yaml --seed 0 --set env.drift_every=500000 \
  --name exp1_reproduction/nb2_drift --out "$OUT" --quiet > "$OUT/nb2.log" 2>&1 &
PID1=$!
"$PY" run.py --config configs/nb2pp.yaml --seed 0 --set env.drift_every=500000 \
  --set 'params.net.lr_schedule="none"' \
  --name exp2b_pp_no_schedule/nb2pp_nosched_drift --out "$OUT" --quiet > "$OUT/nb2pp.log" 2>&1 &
PID2=$!
wait $PID1 || { echo "NB2 run failed, see $OUT/nb2.log"; exit 1; }
wait $PID2 || { echo "NB2++ run failed, see $OUT/nb2pp.log"; exit 1; }

"$PY" - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
runs = {"NB2 (original)": "exp1_reproduction/nb2_drift",
        "NB2++ without LR schedule": "exp2b_pp_no_schedule/nb2pp_nosched_drift"}
print(f"\n{'Method (drift, seed 0)':28s} {'accuracy':>9s} {'reported':>9s} {'regret':>9s} {'reported':>9s}")
ok = True
for label, run in runs.items():
    new = json.loads((out / run / "0.json").read_text())["summary"]
    ref = json.loads((Path("results") / run / "0.json").read_text())["summary"]
    same = new["cumulative_reward"] == ref["cumulative_reward"]
    ok &= same
    print(f"{label:28s} {100 * new['final_accuracy']:8.2f}% {100 * ref['final_accuracy']:8.2f}% "
          f"{new['regret_oracle93']:9.0f} {ref['regret_oracle93']:9.0f}")
print("\nMatches the committed results exactly." if ok else
      "\nDiffers from the committed results (expected on different hardware/BLAS; "
      "differences should be within the seed-to-seed spread in README section 6).")
EOF
