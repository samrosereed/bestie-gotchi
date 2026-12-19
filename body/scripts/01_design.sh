#!/usr/bin/env bash
# Stage 1: generate candidate character designs, then pick one by hand as data/reference.png
set -euo pipefail
python src/generate_candidates.py --n 20 --out outputs/candidates
echo "Now copy your chosen candidate to data/reference.png"
