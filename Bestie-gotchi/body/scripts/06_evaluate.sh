#!/usr/bin/env bash
# Stage 6: metrics, confidence intervals, confusion matrices, figures + judge sensitivity check.
# Runs on CPU too (no generation).
set -euo pipefail
CONDS="base=outputs/eval/base step500=outputs/eval/step500 step1000=outputs/eval/step1000"
python src/evaluate.py --out outputs/results/v3 --cond $CONDS \
  --refs data/dataset/reference --train data/dataset/train
python src/evaluate.py --out outputs/results/v3_neutral --descriptions neutral --cond $CONDS \
  --refs data/dataset/reference --train data/dataset/train
