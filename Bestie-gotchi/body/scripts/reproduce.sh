#!/usr/bin/env bash
# Reproduce training + evaluation from the curated dataset in data/dataset/ (stages 4-6).
# Stages 1-3 involve hand selection; their choices are recorded in configs/selection_v3.json.
set -euo pipefail
bash scripts/04_train.sh outputs/lora_v3
bash scripts/05_generate_eval.sh outputs/lora_v3
bash scripts/06_evaluate.sh
echo "Done. See outputs/results/v3/summary.md"
