#!/usr/bin/env bash
# Stage 4: LoRA fine-tuning of DreamShaper 8 (about 6 minutes on a T4).
set -euo pipefail
OUT=${1:-outputs/lora_v3}
accelerate launch external/diffusers/examples/text_to_image/train_text_to_image_lora.py \
  --pretrained_model_name_or_path="Lykon/dreamshaper-8" \
  --train_data_dir="data/dataset/train" \
  --caption_column="text" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --max_train_steps=1000 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --rank=16 \
  --mixed_precision="fp16" \
  --checkpointing_steps=500 \
  --seed=42 \
  --output_dir="$OUT"
# No --random_flip: the character is asymmetric (flower on one side).
