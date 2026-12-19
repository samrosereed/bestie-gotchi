# Bestie-gotchi 🌸

An AI virtual pet built from two fine-tuned generative models:

- **Brain** (language model): Qwen2.5-0.5B-Instruct (4-bit, MLX) fine-tuned with LoRA. It chats with the player and
  replies in JSON: `{"reply": ..., "mood": "happy|excited|sulky|sleepy", "memory": ..., "scene": ...}`.
- **Body** (image model): DreamShaper 8 (Stable Diffusion 1.5) fine-tuned with LoRA to draw one original character
  consistently in the same four moods.

The game shows the pet image for whatever mood the Brain returns, and keeps a list of memories about the player.

```
player message -> Brain (Qwen + LoRA) -> JSON {reply, mood, memory} -> app shows reply + assets/moods/<mood>.png
```

## Results at a glance

| Part | Evaluation | Baseline | Fine-tuned |
|---|---|---|---|
| Brain | mood accuracy, test set (20 examples) | 0.25 | 1.00 |
| Brain | memory-presence accuracy, test set (20 examples) | 0.50 | 1.00 |
| Brain | JSON / schema validity, test set (20 examples) | 1.00 / 1.00 | 1.00 / 1.00 |
| Body | DINO identity similarity, 40 generated images | 0.733 | 0.877 |
| Body | zero-shot mood accuracy (whole image), 40 generated images | 0.55 | 0.75 |

Details: Brain metrics in [`evaluation/brain/`](evaluation/brain); Body metrics in [`body/results/v3/`](body/results/v3)
and [`body/README.md`](body/README.md).

## Repository structure

```
Bestie-gotchi/
├── README.md                 # this file
├── requirements-brain.txt    # Brain + game app (Apple Silicon Mac, MLX)
├── app/
│   └── bestie_app.py         # Streamlit game: chat + mood image + memories
├── assets/moods/             # the four pet images used by the game (made with the Body LoRA)
├── brain/                    # Brain: config, dataset creation, chat, evaluation, plots
├── data/brain_v2/            # Brain dataset: 889 train / 20 valid / 20 test conversations (JSONL)
├── models/                   # Brain LoRA adapters (final: models/brain_v2_final)
├── evaluation/brain/         # Brain metrics, predictions and graphs
└── body/                     # Body: image-model pipeline, dataset, trained LoRA, results (own README)
```

## Run the game (Apple Silicon Mac)

The Brain runs with MLX, so the game needs a Mac with an Apple Silicon (M-series) chip. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-brain.txt
streamlit run app/bestie_app.py
```

The first launch downloads the base model (`mlx-community/Qwen2.5-0.5B-Instruct-4bit`, ~300 MB) from Hugging Face,
then loads the fine-tuned adapter from `models/brain_v2_final`. Memories are saved to `data/brain/memories.json`
(git-ignored); delete that file to reset the pet's memory.

Terminal version without the UI: `python brain/chat.py` (type `memories` to list them, `exit` to quit).

## Reproduce each part

- **Brain:** evaluate the final adapter on the test set (from the repository root):

  ```bash
  python brain/evaluate.py --adapter models/brain_v2_final --name finetuned_v2_final --data data/brain_v2/test.jsonl
  python brain/evaluate.py --name baseline --data data/brain_v2/test.jsonl      # base model, no adapter
  ```

- **Body:** see [`body/README.md`](body/README.md). It needs a CUDA GPU (a free Google Colab T4 works):
  `cd body && bash scripts/setup.sh && bash scripts/reproduce.sh`.

> **Note on testing.** The game requires an Apple Silicon Mac (MLX). The Body was developed and reproduced on Google Colab without a Mac, so the full game was tested only on Arisa's Mac; on Linux, the app was checked with a stand-in for the language model.


## Credits

Brain: Qwen2.5-0.5B-Instruct (Qwen team), MLX / mlx-lm (Apple). Body: DreamShaper 8 (Lykon, CreativeML OpenRAIL-M),
Hugging Face Diffusers LoRA training script. The pet is an original character.

ICS 691C final project, University of Hawaiʻi at Mānoa.
