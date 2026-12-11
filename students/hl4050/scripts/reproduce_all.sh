#!/usr/bin/env bash
# Use a clean extraction for independent replays. A rerun resumes complete checkpoints.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg
py="${PYTHON:-python3}"
workers="${WORKERS:-11}"
output="${DELIVERABLES_DIR:-$PWD/../deliverables}"
phase="${1:-all}"
if ! [[ "$workers" =~ ^([1-9]|10|11)$ ]]; then
    echo "WORKERS must be 1 through 11." >&2
    exit 2
fi
run() {
    if [[ -f "results/$1.json" && -f "results/$1.npz" ]]; then return; fi
    "$py" scripts/run_experiment.py "$1" --workers "$workers"
}
reports() {
    mkdir -p -- "$output"
    "$py" scripts/report_reproduction.py
    "$py" scripts/report_stage1.py
    "$py" scripts/report_stage2.py
    "$py" scripts/package_final.py materials --dest "$output"
}
case "$phase" in
    reports) reports; exit ;;
    costs) exec "$py" scripts/benchmark_costs.py ;;
    all|experiments) ;;
    *) echo "Usage: scripts/reproduce_all.sh [all|experiments|reports|costs]" >&2; exit 2 ;;
esac
"$py" -m pytest -q
# The full driver uses only the supplied Covertype data. An optional historical
# extraction enables demonstrably identical trajectories to be reused.
test -f data/covtype.data.gz
echo '614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771  data/covtype.data.gz' | sha256sum -c -
if [[ -n "${TRIALS_REPO:-}" ]]; then
    "$py" scripts/import_frozen.py --archive "$TRIALS_REPO"
fi
run a6_replay
"$py" - <<'PY'
import csv
import hashlib
import shutil
from pathlib import Path
import numpy as np
rows = list(csv.DictReader(Path("configs/frozen_trajectory_digests.csv").open()))
row = next(r for r in rows if (r["stream"], r["method"], r["seed"]) == ("C0", "NB2 (T1)", "10"))
with np.load("results/checkpoints/a6_replay/C0/NB2 (T1)/10.npz") as archive:
    digest = hashlib.sha256(archive["cum_reward"].astype("<i8").tobytes()).hexdigest()
if digest != row["reward_sha256"]:
    raise SystemExit("A6 replay diverged from its archived reward path.")
# Reuse the independently verified B3 trajectory on a fresh extraction.
source = Path("results/checkpoints/a6_replay/C0/NB2 (T1)/10.npz")
dest = Path("results/checkpoints/repro_final/C0/NB2 (T1)/10.npz")
if not dest.exists():
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")
    shutil.copyfile(source, tmp)
    tmp.replace(dest)
PY
"$py" scripts/check_replay.py
run repro_check
"$py" scripts/check_printed.py
run repro_final
run stage1_core
run stage1_singles_c0
cuts="$("$py" - <<'PY'
from pathlib import Path
import json
path = Path("configs/overnight_cuts.json")
print(" ".join(str(r["number"]) for r in json.loads(path.read_text()) if r["applied"]) if path.exists() else "")
PY
)"
cut_applied() { [[ " $cuts " == *" $1 "* ]]; }
if ! cut_applied 2; then run stage1_singles_c1; fi
if ! cut_applied 3; then run stage1_f7_f9; fi
if ! cut_applied 6; then
    if cut_applied 1; then
        "$py" scripts/freeze_stage1_scales.py --cut
    else
        run stage1_g_tune
        "$py" scripts/freeze_stage1_scales.py
    fi
    run stage1_g
fi
# The controller reads development trajectories only and commits choices before
# any SnapBack confirmation. Use the packaged repository for its git history.
while :; do
    todo="$("$py" scripts/stage2_control.py)"
    [[ -n "$todo" ]] || break
    while IFS= read -r item; do
        if [[ "$item" == COMMIT_PREREGISTRATION ]]; then
            git add -- docs/PREREGISTRATION_stage2.md configs/stage2_frozen.json
            if ! git diff --cached --quiet -- docs/PREREGISTRATION_stage2.md configs/stage2_frozen.json; then
                git -c user.name='Reproduction runner' -c user.email='reproduction@localhost' commit --only -m 'Freeze SnapBack before confirmation' -- docs/PREREGISTRATION_stage2.md configs/stage2_frozen.json
            fi
        else
            run "$item"
        fi
    done <<< "$todo"
done
if [[ "$phase" == all ]]; then
    "$py" scripts/benchmark_costs.py
    reports
fi
