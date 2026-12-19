#!/usr/bin/env bash
# Stage 7: extra images for the game (more seeds + per-mood negatives), then hand-pick 3-5 per mood
# into app/pet_images/<mood>/.
set -euo pipefail
LORA=${1:-outputs/lora_v3}
python src/make_eval_grid.py --out outputs/game_candidates --lora "$LORA/checkpoint-1000" \
  --seeds 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 --mood_negative
