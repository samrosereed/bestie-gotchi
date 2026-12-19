#!/usr/bin/env bash
# Stage 2: face-only inpainting variants of the reference pet, per mood (settings used for v3).
set -euo pipefail
REF=data/reference.png
FACE="--cx 0.45 --cy 0.45 --w 0.7 --h 0.4"
# Check the face mask first (writes mask_preview.png; red = repainted area)
python src/make_variants_inpaint.py --ref "$REF" $FACE --preview
# 40 variants per mood at guidance 11
python src/make_variants_inpaint.py --ref "$REF" $FACE --per_mood 40 --guidance 11 --out outputs/variants
# Sleepy failed most often: regenerated with the closed-eye prompt fixes, 70 variants at guidance 10
# (guidance 12 and 15 were also explored; 17 was rejected as oversaturated).
python src/make_variants_inpaint.py --ref "$REF" $FACE --moods sleepy --per_mood 70 --guidance 10 --out outputs/variants_sleepy/g10
echo "Now hand-pick 4 training + 1 reference per mood into configs/selection_v3.json"
