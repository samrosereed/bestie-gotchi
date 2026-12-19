"""Shared settings for every Body script (final v3 configuration).

Every script in src/ does `import config`, so prompts, captions, generation and evaluation
always use the same values. Change a value here once and every step picks it up.
Do NOT change CHARACTER / MOOD_WORDS after training: captions and evaluation prompts are
built from them and must match what the LoRA was trained on.
"""

# Base model: DreamShaper 8, a Stable Diffusion 1.5 fine-tune on stylized art (same architecture).
# (Plain SD 1.5, "stable-diffusion-v1-5/stable-diffusion-v1-5", was tried first and drew the cartoon poorly.)
BASE_MODEL = "Lykon/dreamshaper-8"
INPAINT_MODEL = "Lykon/dreamshaper-8-inpainting"

# Rare, made-up trigger token: the LoRA binds it to the character.
TRIGGER = "bgotchi"

# Must match the Brain (LLM) mood labels exactly.
MOODS = ["happy", "excited", "sulky", "sleepy"]

# Fixed character description shared by every mood.
# NOTE (known limitation, kept for reproducibility of v3): the final reference pet has a pink flower,
# black ears and a green circle background, which this description does not fully match.
CHARACTER = ("kawaii chibi mascot, a round pink blob creature with a small green leaf on its head, "
             "big shiny black eyes, pink blush cheeks, simple cute cartoon, "
             "flat colors, thick outline, sticker, white background")

# Expression words per mood. They are placed FIRST in inpainting prompts (earlier tokens weigh more)
# and LAST in captions/evaluation prompts (via prompt_for).
MOOD_WORDS = {
    "happy":   "happy face, gentle closed-mouth smile, peaceful, soft pink blush",
    "excited": "excited face, huge sparkling star eyes, wide open smiling mouth, bright red blush, sparkles, extremely happy",
    "sulky":   "sulky angry face, annoyed, furrowed eyebrows, frowning, eyes looking sideways, angry, puffed cheeks",
    "sleepy":  "sleeping face, closed eyes, eyes shut, -_-, drowsy, tired, zzz",
}

NEGATIVE = ("realistic, photo, 3d, food, dessert, plate, human, girl, "
            "multiple characters, extra limbs, deformed, blurry, low quality, "
            "text, watermark, busy background")

# Moods whose eyes must be closed: these phrases are removed from CHARACTER for them,
# so the prompt/caption does not contradict the image ("big shiny black eyes" vs "closed eyes").
CLOSED_EYE_MOODS = ["sleepy"]
EYE_PHRASES = ["big shiny black eyes"]   # must match the wording in CHARACTER exactly

# Extra negative prompt per mood (used for inpainting variants and, optionally, game images).
MOOD_NEGATIVE = {
    "happy":  "open mouth smile",
    "sulky":  "smiling",
    "sleepy": "open eyes, pupils, big eyes, sparkling eyes, looking at viewer, smiling, happy, ^_^, blush, open mouth, black mouth",
}

# Evaluation seeds. The first five (11-55) were used during development; 66-110 were added for the
# final 10-seed evaluation. Same seeds for every condition => differences come from the weights.
EVAL_SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]

# Generation defaults
STEPS = 25          # DreamShaper's recommended sampling steps
GUIDANCE = 7.0      # classifier-free guidance scale
SIZE = 512          # SD 1.5 native resolution

# Face box (fractions of width/height): inpainting mask and evaluation face crop.
FACE_BOX = (0.45, 0.45, 0.70, 0.40)   # center x, center y, width, height


def get_device():
    """Pick the best available device: CUDA GPU (fp16), Apple Silicon (MPS), or CPU."""
    import torch
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def prompt_for(mood, use_trigger=True):
    """Caption / evaluation prompt: trigger + character description + mood words.
    For closed-eye moods, the open-eye phrase is removed so text and image agree."""
    character = CHARACTER
    if mood in CLOSED_EYE_MOODS:
        for phrase in EYE_PHRASES:
            character = character.replace(phrase + ", ", "").replace(phrase, "")
    who = f"{TRIGGER}, {character}" if use_trigger else character
    return f"{who}, {MOOD_WORDS[mood]}"
