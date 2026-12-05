#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

ENV_NAME="neuralbandit-drift"

# INPLACE=0 (default): run temporary copies, original notebooks are not modified.
# INPLACE=1: overwrite the notebooks with their executed outputs.
INPLACE="${INPLACE:-0}"

# Explicit order (comment out a line to skip a notebook)
NOTEBOOKS=(
    01_data_exploration
    02_contextual_bandit_environment
    03_neuralbandit1_stationary
    04_neuralbandit2_stationary
    05_neuralbandit3_original_stationary
    06_neuralbandit3_modified_stationary
    07_nonstationary
    08_neuralbandit1_adaptive
    09_neuralbandit2_adaptive
    10_neuralbandit3_adaptive
    11_baselines
    12_comparison
)

if [[ "$INPLACE" == "1" ]]; then
    echo "Mode: in-place (notebooks will be overwritten with their outputs)"
else
    echo "Mode: temporary copies (original notebooks are not modified)"
    # Executed copies go to a temporary directory that is deleted on exit
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
fi

total=${#NOTEBOOKS[@]}
i=0

for nb in "${NOTEBOOKS[@]}"; do
    i=$((i + 1))
    echo "[$i/$total] ▶ Running $nb"

    if [[ "$INPLACE" == "1" ]]; then
        out_args=(--inplace)
    else
        out_args=(--output "$nb.ipynb" --output-dir "$tmp")
    fi

    jupyter nbconvert --to notebook --execute "notebooks/$nb.ipynb" \
        "${out_args[@]}" \
        --ExecutePreprocessor.kernel_name="$ENV_NAME" \
        --ExecutePreprocessor.timeout=-1
    echo "[$i/$total] ✔ Finished $nb"
done

echo "Pipeline complete."
