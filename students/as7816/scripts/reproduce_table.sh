#!/usr/bin/env bash
# The whole MIND table (all eight versions of the paper's Table 1) in one command: bash scripts/reproduce_table.sh
# Downloads and prepares MIND, runs every version (seeds 0-9, real week + planted shifts), prints the table.
# LLM answers replay from results/llm_cache/, so no API key is needed. About 5-6 hours on 8 cores (NB2 and NB3 take most of it).
set -euo pipefail
cd "$(dirname "$0")/.."
for size in small large; do python scripts/download_mind.py --size $size; done
for size in small large; do python scripts/preprocess_mind.py --size $size; done
for c in table_mind_e3 table_mind_e4; do python scripts/run_experiment.py --config configs/$c.yaml; done
python scripts/main_result.py table
