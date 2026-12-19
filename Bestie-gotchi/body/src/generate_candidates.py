"""Step 2: generate many candidate designs with base SD 1.5 so you can pick ONE reference pet.

  python generate_candidates.py --n 60 --out candidates/
  python generate_candidates.py --n 60 --out candidates/ --prompt "a tiny blue cloud creature, ..."

Every file is named by its seed, so you can regenerate any image you like exactly.
"""
import argparse
import os

import torch
from diffusers import StableDiffusionPipeline

import config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--out", default="candidates")
    p.add_argument("--prompt", default=config.CHARACTER + ", neutral expression")
    p.add_argument("--start_seed", type=int, default=0)
    a = p.parse_args()

    device, dtype = config.get_device()
    pipe = StableDiffusionPipeline.from_pretrained(config.BASE_MODEL, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False).to(device)
    pipe.set_progress_bar_config(disable=True)
    os.makedirs(a.out, exist_ok=True)

    with open(os.path.join(a.out, "prompt.txt"), "w") as f:
        f.write(a.prompt + "\nNEGATIVE: " + config.NEGATIVE + "\n")

    for seed in range(a.start_seed, a.start_seed + a.n):
        g = torch.Generator("cpu").manual_seed(seed)
        img = pipe(a.prompt, negative_prompt=config.NEGATIVE, num_inference_steps=config.STEPS,
                   guidance_scale=config.GUIDANCE, height=config.SIZE, width=config.SIZE,
                   generator=g).images[0]
        img.save(os.path.join(a.out, f"seed{seed:04d}.png"))
        print("saved seed", seed)


if __name__ == "__main__":
    main()
