import json
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from config import SYSTEM_PROMPT

# Paths are relative to the repository root, so the app works from any working directory.
ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
ADAPTER_PATH = str(ROOT / "models" / "brain_v2_final")
MEMORY_PATH = ROOT / "data" / "brain" / "memories.json"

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
    context += """
Additional memory rules:
- Save important personal facts, including names,
  preferences, achievements, and plans.
- Preserve specific details from the user's message.
- If the user mentions a pet's name, include the name
  in the memory.
- Answer questions directly using known memories.
- Do not invent personal facts.
- When recalling an existing fact, set memory to null.

- When the user shares a new personal preference,
  name, achievement, or plan, the memory field
  must contain that information.
- Do not return null for a new personal fact.
- Only return null when there is no new information
  to remember.

Example of saving a new memory:

User: My favorite flower is a rose.
Response:
{"reply": "Roses are so pretty, bestie!", "mood": "happy", "memory": "User's favorite flower is a rose.", "scene": null}

Examples of memory recall:

Known memory: User has a cat named Luna.
User: What is my cat's name?
Response:
{"reply": "Your cat's name is Luna, bestie!", "mood": "happy", "memory": null, "scene": null}

Known memory: User's favorite food is sushi.
User: Do you remember my favorite food?
Response:
{"reply": "Of course! Your favorite food is sushi!", "mood": "happy", "memory": null, "scene": null}

The examples above demonstrate response behavior only.
Use actual known memories to answer the current user.
"""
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

    # Fallback for explicit personal preferences
    if result["memory"] is None:
        match = re.fullmatch(
            r"My favorite ([\w ]+) is ([^?!.\n]+)[.!]?",
            user_message.strip(),
            re.IGNORECASE
        )

        if match:
            category = match.group(1).strip().lower()
            preference = match.group(2).strip()

            result["memory"] = (
                f"User's favorite {category} is {preference}."
            )

    # Prevent duplicate memories
    if result["memory"] in memories:
        result["memory"] = None

    save_memory(result["memory"])

    print("FINAL MEMORY:", result["memory"])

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
