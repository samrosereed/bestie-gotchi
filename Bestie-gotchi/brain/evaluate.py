import json
import argparse
from pathlib import Path
from collections import Counter

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from config import MODEL_ID, MOODS

parser = argparse.ArgumentParser()
parser.add_argument("--adapter", default=None)
parser.add_argument("--name", default=None)
parser.add_argument(
    "--data",
    default="data/brain/test.jsonl"
)
args = parser.parse_args()

model_name = args.name or (
    "finetuned" if args.adapter else "baseline"
)

model, tokenizer = load(
    MODEL_ID,
    adapter_path=args.adapter
)

with open(args.data, encoding="utf-8") as f:
    test_data = [json.loads(line) for line in f]

results = []

for i, example in enumerate(test_data):
    messages = example["messages"]
    expected = json.loads(messages[-1]["content"])

    prompt = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True
    )

    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=150,
        sampler=make_sampler(temp=0.0),
        verbose=False
    )

    try:
        predicted = json.loads(response)
        json_valid = True
    except json.JSONDecodeError:
        predicted = None
        json_valid = False

    schema_valid = (
        isinstance(predicted, dict)
        and set(predicted.keys()) ==
        {"reply", "mood", "memory", "scene"}
        and isinstance(predicted["reply"], str)
        and predicted["mood"] in MOODS
        and (
            predicted["memory"] is None
            or isinstance(predicted["memory"], str)
        )
        and (
            predicted["scene"] is None
            or isinstance(predicted["scene"], str)
        )
    )

    mood_correct = (
        schema_valid
        and predicted["mood"] == expected["mood"]
    )

    memory_correct = (
        schema_valid
        and (predicted["memory"] is None)
        == (expected["memory"] is None)
    )

    results.append({
        "user": messages[-2]["content"],
        "expected": expected,
        "raw_response": response,
        "predicted": predicted,
        "json_valid": json_valid,
        "schema_valid": schema_valid,
        "mood_correct": mood_correct,
        "memory_presence_correct": memory_correct
    })

    print(
        f"[{i+1}/{len(test_data)}] "
        f"Expected: {expected['mood']} | "
        f"Predicted: "
        f"{predicted.get('mood') if isinstance(predicted, dict) else 'INVALID'}"
    )

n = len(results)

metrics = {
    "model": model_name,
    "test_examples": n,
    "json_validity": sum(
        r["json_valid"] for r in results
    ) / n,
    "schema_validity": sum(
        r["schema_valid"] for r in results
    ) / n,
    "mood_accuracy": sum(
        r["mood_correct"] for r in results
    ) / n,
    "memory_presence_accuracy": sum(
        r["memory_presence_correct"] for r in results
    ) / n
}

output_dir = Path("evaluation/brain")
output_dir.mkdir(parents=True, exist_ok=True)

with open(
    output_dir / f"{model_name}_results.json",
    "w", encoding="utf-8"
) as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(
    output_dir / f"{model_name}_metrics.json",
    "w", encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=2)

print("\n--- EVALUATION RESULTS ---")

for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.1%}")
    else:
        print(f"{key}: {value}")

print("\nResults saved to evaluation/brain/")