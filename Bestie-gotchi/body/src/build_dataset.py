"""Build the training and reference sets from hand-picked inpainting variants.

The picks are stored in a JSON file (configs/selection_v3.json) so the dataset can be rebuilt exactly.

  python src/build_dataset.py --selection configs/selection_v3.json --out data/dataset

Output:
  data/dataset/train/<mood>_01.png ... <mood>_04.png   (16 images)
  data/dataset/reference/<mood>_ref.png                (4 held-out images, never used for training)

Safety checks: every file must exist, exactly the requested number of training images per mood,
and no reference image may also be a training image.
"""
import argparse
import json
import os
import shutil

import config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selection", default="configs/selection_v3.json")
    p.add_argument("--out", default="data/dataset")
    a = p.parse_args()

    sel = json.load(open(a.selection))
    pattern = sel.get("filename_pattern", "{mood}_inp_seed{seed:03d}.png")
    per_mood = sel.get("train_per_mood", 4)

    def src(mood, seed):
        folder = sel["moods"][mood]["folder"]
        return os.path.join(folder, pattern.format(mood=mood, seed=seed))

    # check everything before touching the output folders
    missing = []
    for mood in config.MOODS:
        m = sel["moods"][mood]
        if len(m["train"]) != per_mood:
            raise SystemExit(f"{mood}: expected {per_mood} training seeds, got {len(m['train'])}")
        if m["reference"] in m["train"]:
            raise SystemExit(f"{mood}: reference seed {m['reference']} is also a training seed")
        missing += [src(mood, s) for s in m["train"] + [m["reference"]] if not os.path.exists(src(mood, s))]
    if missing:
        raise SystemExit("missing files:\n  " + "\n  ".join(missing))

    train_dir, ref_dir = os.path.join(a.out, "train"), os.path.join(a.out, "reference")
    for d in (train_dir, ref_dir):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    for mood in config.MOODS:
        m = sel["moods"][mood]
        for i, s in enumerate(m["train"], 1):
            shutil.copy(src(mood, s), os.path.join(train_dir, f"{mood}_{i:02d}.png"))
        shutil.copy(src(mood, m["reference"]), os.path.join(ref_dir, f"{mood}_ref.png"))
    print(f"train: {len(os.listdir(train_dir))} images -> {train_dir}")
    print(f"reference: {len(os.listdir(ref_dir))} images -> {ref_dir}")


if __name__ == "__main__":
    main()
