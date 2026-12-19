#!/usr/bin/env bash
# Stage 5: evaluation images. Same 4 prompts x 10 seeds (config.EVAL_SEEDS) for every condition.
set -euo pipefail
LORA=${1:-outputs/lora_v3}
python src/make_eval_grid.py --out outputs/eval/base                                        # no-training baseline
python src/make_eval_grid.py --out outputs/eval/step500  --lora "$LORA/checkpoint-500"
python src/make_eval_grid.py --out outputs/eval/step1000 --lora "$LORA/checkpoint-1000"
