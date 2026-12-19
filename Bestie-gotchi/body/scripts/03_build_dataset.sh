#!/usr/bin/env bash
# Stage 3: build the dataset from the hand-picked selection and write captions.
set -euo pipefail
python src/build_dataset.py --selection configs/selection_v3.json --out data/dataset
python src/count_tokens.py                      # every caption must fit CLIP's 77 tokens
python src/make_captions.py --folder data/dataset/train
