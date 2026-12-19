import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from config import SYSTEM_PROMPT

MODEL_NAME = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
ADAPTER_PATH = "models/brain_best"
MEMORY_PATH = Path("data/brain/memories.json")

MOODS = {"happy", "excited", "sulky", "sleepy"}

# Load the fine-tuned model
executor = ThreadPoolExecutor(max_workers=1)

def load_model():
    from mlx_lm import load

    print("Loading Bestie-gotchi...")

    return load(
        MODEL_NAME,
        adapter_path=ADAPTER_PATH
    )

model, tokenizer = executor.submit(load_model).result()

# Load previously saved memories
if MEMORY_PATH.exists():
    with open(MEMORY_PATH, "r") as f:
        memories = json.load(f)
else:
    memories = []

history = []
current_mood = "happy"


def save_memory(memory):
    if memory and memory not in memories:
        memories.append(memory)

        MEMORY_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(MEMORY_PATH, "w") as f:
            json.dump(
                memories,
                f,
                indent=2,
                ensure_ascii=False
            )


def _chat(user_message):
    from mlx_lm import generate

    global current_mood

    context = SYSTEM_PROMPT
    context += f"\nCurrent pet mood: {current_mood}"

    if memories:
        context += "\nKnown memories:\n"
        context += "\n".join(memories[-10:])

    messages = [
        {"role": "system", "content": context}
    ]

    messages.extend(history[-6:])

    messages.append({
        "role": "user",
        "content": user_message
    })

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Generate the model response using an MLX stream
    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=200,
        verbose=False
    )

    print("\nRAW MODEL OUTPUT:", repr(response))

    # Parse and validate the model's JSON response
    try:
        result = json.loads(response.strip())

        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")

        if set(result) != {"reply", "mood", "memory", "scene"}:
            raise ValueError("Unexpected response fields")

        if not isinstance(result["reply"], str):
            raise ValueError("Invalid reply")

        if result["mood"] not in MOODS:
            raise ValueError("Invalid mood")

        if result["memory"] is not None and not isinstance(
            result["memory"], str
        ):
            raise ValueError("Invalid memory")

    except (ValueError, TypeError):
        print("Invalid model response:", response)
        return {
            "reply": "Oops! Can you say that again?",
            "mood": current_mood,
            "memory": None,
            "scene": None
        }

    current_mood = result["mood"]

    save_memory(result["memory"])

    history.append({
        "role": "user",
        "content": user_message
    })

    history.append({
        "role": "assistant",
        "content": json.dumps(
            result,
            ensure_ascii=False
        )
    })

    return result

def chat(user_message):
    return executor.submit(_chat, user_message).result()

# Interactive terminal demo
if __name__ == "__main__":
    print("\nBestie-gotchi is ready! 💕")
    print("Type 'exit' to quit.")
    print("Type 'memories' to view saved memories.")
    print("-" * 45)

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() == "exit":
            print("Bestie-gotchi: Bye bestie! 💕")
            break

        if user_input.lower() == "memories":
            print(json.dumps(
                memories,
                indent=2,
                ensure_ascii=False
            ))
            continue

        if not user_input:
            continue

        result = chat(user_input)

        print(f"\nBestie-gotchi: {result['reply']}")
        print(f"Mood: {result['mood']}")
        print(f"Memory: {result['memory']}")
        print(f"Scene: {result['scene']}")
