# Bestie-gotchi Body (image model)

LoRA fine-tuning of Stable Diffusion (DreamShaper 8) to draw **one original character consistently in four moods**
(happy, excited, sulky, sleepy) for *Bestie-gotchi*, an AI virtual pet. A separate language model (the "Brain",
built by my project partner) chooses the mood; this repository contains the image model (the "Body"), its data
pipeline, and a controlled evaluation against the untrained base model. The game app that joins the Brain and the
Body is in [`../app`](../app); the final mood images it shows are in [`../assets/moods`](../assets/moods).

- **Data:** 16 training images (4 per mood) + 4 held-out reference images, built by face-only inpainting of one design
- **Model:** DreamShaper 8 (SD 1.5 architecture) + LoRA (rank 16) on U-Net attention layers, trigger token `bgotchi`
- **Training:** 1,000 steps, ~6 minutes on a free Google Colab Tesla T4
- **Evaluation:** base vs. LoRA step 500 vs. step 1,000; same 4 prompts x 10 seeds per condition; DINO, CLIP-I, CLIP-T,
  zero-shot mood accuracy (whole image and face crop), memorization, diversity, 95% bootstrap CIs, judge sensitivity check

## Results (v3, evaluation set of 40 images per condition)

| Metric | Base (no LoRA) | LoRA step 500 | LoRA step 1,000 |
|---|---|---|---|
| DINO identity similarity | 0.733 [0.720, 0.747] | **0.887** [0.880, 0.894] | 0.877 [0.870, 0.884] |
| CLIP-I | 0.817 | **0.931** | 0.924 |
| CLIP-T | 0.216 | 0.223 | **0.233** |
| Mood accuracy (whole image, chance 0.25) | 0.550 | 0.625 | **0.750** |
| Mood accuracy (face crop) | 0.425 | 0.450 | **0.500** |
| Diversity (higher = more varied) | **0.239** | 0.085 | 0.067 |

- The LoRA learned the character: identity similarity rose well outside the confidence intervals.
- Moods improved unevenly: sulky face accuracy 0.4 -> 0.9, excited 1.0, sleepy 0.4 -> 0.0.
- Judge sensitivity check: with neutral mood wording, happy and excited swap (CLIP cannot separate them on this
  character); sulky, sleepy and overall accuracy are unchanged.
- Consistency came at the cost of diversity, because every training image shares one inpainted body.

Full tables and figures: [`results/v3/`](results/v3). The written report describes the methods and analysis in detail.

## Repository structure

```
body/
├── README.md
├── requirements.txt          # Python dependencies (pinned diffusers commit)
├── environment.yml           # optional conda environment (installs requirements.txt)
├── configs/
│   └── selection_v3.json     # hand-picked training/reference images (makes the dataset rebuildable)
├── src/
│   ├── config.py             # single source of truth: model, trigger, moods, prompts, seeds, face box
│   ├── generate_candidates.py    # stage 1: candidate character designs (text-to-image)
│   ├── make_variants_inpaint.py  # stage 2: face-only inpainting per mood (final method)
│   ├── make_variants.py          # stage 2 alternative tried first: img2img (kept for comparison)
│   ├── build_dataset.py          # stage 3: build train/reference sets from configs/selection_v3.json
│   ├── count_tokens.py           # stage 3: check captions fit CLIP's 77-token limit
│   ├── make_captions.py          # stage 3: write metadata.jsonl captions
│   ├── make_eval_grid.py         # stages 5/7: fixed-seed evaluation and game images (+ grid.png)
│   └── evaluate.py               # stage 6: all metrics, CIs, confusion matrices, figures
├── scripts/
│   ├── setup.sh              # install deps, clone pinned diffusers (training script), fix torchao
│   ├── 01_design.sh ... 07_game_images.sh   # one script per pipeline stage
│   └── reproduce.sh          # stages 4-6: train + generate + evaluate from data/dataset
├── data/                     # the exact dataset used: reference.png, 16 training + 4 reference images, captions
├── models/lora_v3_step1000/  # the trained LoRA (12.8 MB), the checkpoint evaluated in the report
├── results/v3/               # final metrics tables and figures from the reported run
├── results/v3_neutral/       # the same evaluation with neutral mood descriptions (judge sensitivity check)
└── notebooks/
    └── development_notebook.ipynb   # the Colab notebook actually used (cells 22, 29, 33, 37 = v3 dataset, training, evaluation, sensitivity)
```

Generated artifacts (candidates, variants, LoRA weights, evaluation images) go to `outputs/` and are git-ignored.

## Setup

**Google Colab (what this project used):** Runtime -> Change runtime type -> T4 GPU, then:

```bash
!git clone <this repo> && cd Bestie-gotchi/body
!bash scripts/setup.sh
```

**Local Linux GPU / cluster** (from the `body/` folder):

```bash
cd body
conda env create -f environment.yml && conda activate bestie-body   # or: python -m venv .venv && source .venv/bin/activate
bash scripts/setup.sh
```

`setup.sh` installs `requirements.txt`, clones the diffusers repository at the pinned commit into `external/`
(the LoRA training script lives in its `examples/` folder, not in the pip package), uninstalls `torchao`
(an old Colab version breaks LoRA loading), and writes a default `accelerate` config.

Hardware: training needs a CUDA GPU with ~12 GB+ VRAM (tested on a 16 GB T4). Evaluation (`06_evaluate.sh`) also runs on CPU.

## Reproducing the results

All commands run from the `body/` folder.

**Quick path (from the curated dataset):** with `data/dataset/` in place,

```bash
bash scripts/reproduce.sh     # train (stage 4), generate evaluation images (5), evaluate (6)
```

Results appear in `outputs/results/v3/summary.md` and `outputs/results/v3_neutral/` (sensitivity check).
Seeds are fixed (`config.EVAL_SEEDS`, training seed 42), so regenerated images match up to GPU nondeterminism.

**Full pipeline (from scratch):**

| Stage | Command | Output | Manual step |
|---|---|---|---|
| 1 Design | `bash scripts/01_design.sh` | `outputs/candidates/` | copy chosen design to `data/reference.png` |
| 2 Variants | `bash scripts/02_variants.sh` | `outputs/variants/`, `outputs/variants_sleepy/` | pick 4 + 1 per mood into `configs/selection_v3.json` |
| 3 Dataset | `bash scripts/03_build_dataset.sh` | `data/dataset/` + captions | |
| 4 Train | `bash scripts/04_train.sh` | `outputs/lora_v3/` (checkpoints 500, 1000) | |
| 5 Eval images | `bash scripts/05_generate_eval.sh` | `outputs/eval/{base,step500,step1000}/` | |
| 6 Evaluate | `bash scripts/06_evaluate.sh` | `outputs/results/v3/`, `v3_neutral/` | |
| 7 Game images | `bash scripts/07_game_images.sh` | `outputs/game_candidates/` | pick the best image per mood into `../assets/moods/<mood>.png` |

Stages 1 and 2 are sampled from the model and then curated by hand, so a from-scratch run produces a different (but
equivalent) dataset unless the same picks are used. The exact picks for the reported run are in `configs/selection_v3.json`.

## Use the trained model without retraining

`models/lora_v3_step1000/pytorch_lora_weights.safetensors` is the LoRA evaluated in the report (v3 dataset, step 1,000).
To generate images with it on a GPU (from the `body/` folder, after `bash scripts/setup.sh`):

```bash
python src/make_eval_grid.py --out outputs/eval/step1000 --lora models/lora_v3_step1000
```

In your own code:

```python
from diffusers import StableDiffusionPipeline
import torch
pipe = StableDiffusionPipeline.from_pretrained("Lykon/dreamshaper-8", torch_dtype=torch.float16).to("cuda")
pipe.load_lora_weights("models/lora_v3_step1000")
image = pipe("bgotchi, kawaii chibi mascot, ..., sulky angry face, furrowed eyebrows",
             num_inference_steps=25, guidance_scale=7.0).images[0]
```

## Key settings (all in `src/config.py` and `scripts/04_train.sh`)

| Setting | Value | Why |
|---|---|---|
| Base model | `Lykon/dreamshaper-8` | SD 1.5 architecture, much better at stylized cartoons than plain SD 1.5 |
| Trigger token | `bgotchi` | rare token the LoRA binds to the character |
| Variant method | inpainting, face oval (0.45, 0.45, 0.70 x 0.40), strength 1.0, guidance 11 (sleepy: 10) | keeps the body identical, changes only the expression (img2img barely changed faces) |
| LoRA | rank 16, alpha 16, attention q/k/v/out | standard capacity; cross-attention is where text conditions the image |
| Optimization | lr 1e-4 constant, batch 1, 1,000 steps, fp16, seed 42 | standard LoRA values; fits a free T4 |
| Augmentation | none (no horizontal flip) | the character is asymmetric |
| Sampling | 25 steps, guidance 7.0, fixed negative prompt, safety checker off | model-card defaults; safety checker produced false-positive black images |
| Captions | trigger + description + mood words, <= 77 tokens, eye phrase removed for sleepy | longer captions are silently truncated; text must not contradict the image |
| Evaluation | 4 moods x 10 seeds per condition; DINOv2-base, CLIP ViT-L/14; 2,000 bootstrap resamples | controlled comparison with uncertainty estimates |

## Using the images in the game

The game (`../app/bestie_app.py`, Streamlit) shows `../assets/moods/<mood>.png` for the mood returned by the Brain.
Those four images were chosen from the LoRA's outputs (stage 7). See the top-level README to run the game.

## Troubleshooting

- `ImportError: Found an incompatible version of torchao` -> `pip uninstall -y torchao` (done by `setup.sh`).
- `Torch not compiled with CUDA enabled` on Colab -> the session has no GPU; switch the runtime to T4.
- `make_eval_grid.py: unrecognized arguments: --seeds` -> an old copy of the script; use the one in `src/`.
- Black images -> the safety checker; all scripts load pipelines with `safety_checker=None`.

## Limitations

4 training images per mood on one identical body (low diversity); 10 evaluation images per mood (noisy per-mood
scores); zero-shot CLIP cannot separate happy from excited on this character; no human evaluation; development
decisions used the first five evaluation seeds. See the report for details.

## Credits and licenses

- Base models: [DreamShaper 8](https://huggingface.co/Lykon/dreamshaper-8) and its inpainting variant (CreativeML OpenRAIL-M).
- Training script: [Hugging Face Diffusers](https://github.com/huggingface/diffusers) `examples/text_to_image/train_text_to_image_lora.py` (Apache 2.0).
- Metrics follow DreamBooth (Ruiz et al., CVPR 2023); LoRA (Hu et al., ICLR 2022).
- The character is an original design; no existing characters were named in prompts.

Body by Samantha Reed, ICS 691C, University of Hawaiʻi at Mānoa.
