#!/usr/bin/env bash
# One-time environment setup (Google Colab T4, a Linux GPU machine, or Koa).
# Run from the repository root:  bash scripts/setup.sh
set -euo pipefail

pip install -q -r requirements.txt

# The LoRA training script lives in the diffusers repo (examples/), not in the pip package.
# Pinned to the commit used for this project's runs.
DIFFUSERS_COMMIT=7db8167bea15e9ee2db2dc23d0436ddfa6f719a8
if [ ! -d external/diffusers ]; then
  git clone -q https://github.com/huggingface/diffusers external/diffusers
  (cd external/diffusers && git checkout -q "$DIFFUSERS_COMMIT" || echo "warning: commit not found, using latest")
fi

# Colab ships an old torchao that makes PEFT refuse to load LoRA layers ("incompatible version of torchao").
pip uninstall -y -q torchao || true

accelerate config default >/dev/null
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
