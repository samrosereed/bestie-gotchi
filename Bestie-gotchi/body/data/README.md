# data/

The exact data used for the reported run (included in the repository):
(about 21 PNGs at 512x512); everything else is generated into `outputs/` and git-ignored.

```
data/
  reference.png              # the chosen character design (stage 1)
  dataset/
    train/                   # 16 training images: <mood>_01.png ... <mood>_04.png
      metadata.jsonl         # captions, written by src/make_captions.py
    reference/               # 4 held-out reference images: <mood>_ref.png (never used for training)
```

How these were made:
1. `reference.png`: picked from 20 candidates (`scripts/01_design.sh`).
2. Mood variants: face-only inpainting of `reference.png` (`scripts/02_variants.sh`).
3. `dataset/`: built from the picks in `configs/selection_v3.json` (`scripts/03_build_dataset.sh`).

All images are synthetic (generated with DreamShaper 8); the character is an original design.
