"""Steps 3 and 7: generate the FIXED evaluation set (every mood x every eval seed) and a grid image.

Before training (base model, no trigger word, since base SD doesn't know it):
  python make_eval_grid.py --out eval/base

After training (same prompts + same seeds, with a LoRA checkpoint):
  python make_eval_grid.py --out eval/lora_step1000 --lora lora_out/checkpoint-1000

Put base/grid.png next to lora/grid.png and you have your before/after figure.
"""
import argparse
import json
import os

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image, ImageDraw

import config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--lora", default=None, help="folder containing pytorch_lora_weights.safetensors")
    p.add_argument("--lora_scale", type=float, default=1.0)
    p.add_argument("--seeds", type=int, nargs="*", default=None,
                   help="extra seeds for GAME images (default: the fixed EVAL_SEEDS used for evaluation)")
    p.add_argument("--mood_negative", action="store_true",
                   help="also use MOOD_NEGATIVE from config.py (for game images only, not evaluation)")
    p.add_argument("--moods", nargs="*", default=None, help="only these moods, e.g. --moods sulky sleepy")
    a = p.parse_args()
    seeds = a.seeds or config.EVAL_SEEDS

    device, dtype = config.get_device()
    pipe = StableDiffusionPipeline.from_pretrained(config.BASE_MODEL, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False).to(device)
    pipe.set_progress_bar_config(disable=True)
    use_trigger = a.lora is not None
    if a.lora:
        pipe.load_lora_weights(a.lora)
    kwargs = {"cross_attention_kwargs": {"scale": a.lora_scale}} if a.lora else {}

    os.makedirs(a.out, exist_ok=True)
    log, rows = [], []
    for mood in (a.moods or config.MOODS):
        prompt = config.prompt_for(mood, use_trigger=use_trigger)
        negative = config.NEGATIVE
        if a.mood_negative and getattr(config, "MOOD_NEGATIVE", {}).get(mood):
            negative = f"{config.MOOD_NEGATIVE[mood]}, {negative}"
        row = []
        for seed in seeds:
            g = torch.Generator("cpu").manual_seed(seed)
            img = pipe(prompt, negative_prompt=negative, num_inference_steps=config.STEPS,
                       guidance_scale=config.GUIDANCE, height=config.SIZE, width=config.SIZE,
                       generator=g, **kwargs).images[0]
            name = f"{mood}_seed{seed}.png"
            img.save(os.path.join(a.out, name))
            log.append({"file": name, "mood": mood, "seed": seed, "prompt": prompt})
            row.append(img)
        rows.append((mood, row))

    with open(os.path.join(a.out, "eval_log.json"), "w") as f:
        json.dump({"lora": a.lora, "lora_scale": a.lora_scale, "images": log}, f, indent=1)
    save_grid(rows, os.path.join(a.out, "grid.png"))
    print("saved", len(log), "images and grid.png to", a.out)


def save_grid(rows, path, cell=256, label_w=90):
    cols = len(rows[0][1])
    grid = Image.new("RGB", (label_w + cols * cell, len(rows) * cell), "white")
    draw = ImageDraw.Draw(grid)
    for r, (mood, imgs) in enumerate(rows):
        draw.text((8, r * cell + cell // 2), mood, fill="black")
        for c, img in enumerate(imgs):
            grid.paste(img.resize((cell, cell)), (label_w + c * cell, r * cell))
    grid.save(path)


if __name__ == "__main__":
    main()
