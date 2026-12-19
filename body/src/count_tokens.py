"""Check that every caption / prompt fits CLIP's 77-token limit (longer text is silently truncated).

  python src/count_tokens.py
"""
from transformers import CLIPTokenizer

import config

LIMIT = 77


def main():
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")   # same tokenizer as SD 1.5
    ok = True
    for mood in config.MOODS:
        n = len(tok(config.prompt_for(mood)).input_ids)                    # includes start/end tokens
        status = "ok" if n <= LIMIT else "TOO LONG (will be truncated)"
        ok &= n <= LIMIT
        print(f"{mood:8s} {n:3d} tokens  {status}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
