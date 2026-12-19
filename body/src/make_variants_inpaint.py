"""Better Step 4: change ONLY the face of your reference pet with inpainting.

The body, colors and leaf stay pixel-identical; only the area inside the face mask is repainted
with each mood's expression. This gives the most consistent dataset.

1) Check the mask first (writes mask_preview.png showing the area that will be repainted in red):
   python make_variants_inpaint.py --ref reference.png --preview
   Adjust --cx --cy --w --h until the red oval covers the eyes and mouth (and a little around them).

2) Generate:
   python make_variants_inpaint.py --ref reference.png --per_mood 8 --out variants_inpaint/

All mask numbers are fractions of the image size (0-1): cx, cy = center of the face; w, h = oval size.
"""
import argparse
import os

from PIL import Image, ImageDraw

import config

INPAINT_MODEL = config.INPAINT_MODEL   # matches the DreamShaper 8 base model


def make_mask(size, cx, cy, w, h):
    mask = Image.new("L", (size, size), 0)               # black = keep
    d = ImageDraw.Draw(mask)
    x0, y0 = (cx - w / 2) * size, (cy - h / 2) * size
    x1, y1 = (cx + w / 2) * size, (cy + h / 2) * size
    d.ellipse([x0, y0, x1, y1], fill=255)                # white = repaint
    return mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--out", default="variants_inpaint")
    p.add_argument("--per_mood", type=int, default=8)
    p.add_argument("--cx", type=float, default=config.FACE_BOX[0])
    p.add_argument("--cy", type=float, default=config.FACE_BOX[1])
    p.add_argument("--w", type=float, default=config.FACE_BOX[2])
    p.add_argument("--h", type=float, default=config.FACE_BOX[3])
    p.add_argument("--guidance", type=float, default=9.0)
    p.add_argument("--preview", action="store_true", help="only write mask_preview.png and stop")
    p.add_argument("--moods", nargs="*", default=None, help="only these moods, e.g. --moods sleepy")
    a = p.parse_args()

    ref = Image.open(a.ref).convert("RGB").resize((config.SIZE, config.SIZE))
    mask = make_mask(config.SIZE, a.cx, a.cy, a.w, a.h)

    red = Image.new("RGB", ref.size, (255, 0, 0))
    Image.composite(Image.blend(ref, red, 0.5), ref, mask).save("mask_preview.png")
    print("wrote mask_preview.png (red = area that will be repainted)")
    if a.preview:
        return

    import torch
    from diffusers import StableDiffusionInpaintPipeline

    device, dtype = config.get_device()
    pipe = StableDiffusionInpaintPipeline.from_pretrained(INPAINT_MODEL, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False).to(device)
    pipe.set_progress_bar_config(disable=True)

    for mood in (a.moods or config.MOODS):
        folder = os.path.join(a.out, mood)
        os.makedirs(folder, exist_ok=True)
        character = config.CHARACTER
        # Moods whose eyes must NOT be open: drop the "big shiny eyes" phrase so it can't fight the mood words
        if mood in getattr(config, "CLOSED_EYE_MOODS", []):
            for phrase in getattr(config, "EYE_PHRASES", []):
                character = character.replace(phrase + ", ", "").replace(phrase, "")
        prompt = f"{config.MOOD_WORDS[mood]}, {character}"   # expression first
        negative = config.NEGATIVE
        extra_neg = getattr(config, "MOOD_NEGATIVE", {}).get(mood)
        if extra_neg:
            negative = f"{extra_neg}, {negative}"
        print(f"[{mood}] prompt: {prompt}\n[{mood}] negative: {negative}")
        for seed in range(a.per_mood):
            g = torch.Generator("cpu").manual_seed(2000 + seed)
            img = pipe(prompt, image=ref, mask_image=mask, negative_prompt=negative,
                       num_inference_steps=config.STEPS, guidance_scale=a.guidance,
                       strength=1.0, generator=g).images[0]
            img.save(os.path.join(folder, f"{mood}_inp_seed{seed:03d}.png"))
        print("done", mood)


if __name__ == "__main__":
    main()
