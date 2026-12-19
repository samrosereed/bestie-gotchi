"""Step 4: make mood variants of your chosen reference pet with img2img.

The body stays close to your reference; the prompt changes the face.

  python make_variants.py --ref reference.png --per_mood 15 --strength 0.75 --out variants/

Try strength 0.7 (close to reference) to 0.85 (bigger face change, body may drift).
For the most consistent results use make_variants_inpaint.py instead (repaints only the face).
Then hand-pick the best images into dataset/train and dataset/reference.
"""
import argparse
import os

import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

import config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--per_mood", type=int, default=15)
    p.add_argument("--strength", type=float, default=0.75)
    p.add_argument("--out", default="variants")
    p.add_argument("--guidance", type=float, default=9.0, help="higher = follows the mood words more strongly")
    a = p.parse_args()

    device, dtype = config.get_device()
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(config.BASE_MODEL, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False).to(device)
    pipe.set_progress_bar_config(disable=True)
    ref = Image.open(a.ref).convert("RGB").resize((config.SIZE, config.SIZE))

    for mood in config.MOODS:
        folder = os.path.join(a.out, mood)
        os.makedirs(folder, exist_ok=True)
        # Mood words FIRST: SD 1.5 weights early words more, so the expression actually changes
        prompt = f"{config.MOOD_WORDS[mood]}, {config.CHARACTER}"
        for seed in range(a.per_mood):
            g = torch.Generator("cpu").manual_seed(1000 + seed)
            img = pipe(prompt, image=ref, strength=a.strength, negative_prompt=config.NEGATIVE,
                       num_inference_steps=config.STEPS, guidance_scale=a.guidance,
                       generator=g).images[0]
            img.save(os.path.join(folder, f"{mood}_s{a.strength}_seed{seed:03d}.png"))
        print("done", mood)


if __name__ == "__main__":
    main()
