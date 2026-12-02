#!/usr/bin/env bash
# Main result in one command: bash scripts/reproduce_main.sh
# Downloads and prepares MIND, runs NB1 and the full model (seeds 0-9, real week + planted shifts), prints the table.
# LLM answers replay from results/llm_cache/, so no API key is needed. About 30 minutes on 8 cores after the download.
set -euo pipefail
cd "$(dirname "$0")/.."
for size in small large; do python scripts/download_mind.py --size $size; done
for size in small large; do python scripts/preprocess_mind.py --size $size; done
for c in main_mind_e3 main_mind_e4; do python scripts/run_experiment.py --config configs/$c.yaml; done
python scripts/main_result.py main
