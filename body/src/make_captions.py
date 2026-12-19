"""Step 5: write metadata.jsonl captions for the training folder.

Name your training images so the mood is the first word: happy_01.png, sulky_04.png, ...
  python make_captions.py --folder dataset/train

Produces dataset/train/metadata.jsonl, the format the diffusers training script reads:
  {"file_name": "happy_01.png", "text": "bgotchi, a small round pink ..., happy expression, ..."}
Open the file afterwards and hand-edit any caption that needs a detail (e.g. "tilting head").
"""
import argparse
import json
import os
from collections import Counter

import config

EXTS = (".png", ".jpg", ".jpeg", ".webp")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default="dataset/train")
    a = p.parse_args()

    rows, counts = [], Counter()
    for name in sorted(os.listdir(a.folder)):
        if not name.lower().endswith(EXTS):
            continue
        mood = name.split("_")[0].lower()
        if mood not in config.MOODS:
            raise SystemExit(f"{name}: filename must start with one of {config.MOODS}")
        rows.append({"file_name": name, "text": config.prompt_for(mood)})
        counts[mood] += 1

    with open(os.path.join(a.folder, "metadata.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} captions; per mood: {dict(counts)}")
    if len(set(counts.values())) > 1:
        print("warning: moods are unbalanced")


if __name__ == "__main__":
    main()
