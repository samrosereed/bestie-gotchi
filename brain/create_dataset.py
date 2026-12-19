import json
import random
from pathlib import Path
from config import SYSTEM_PROMPT

random.seed(42)

DATA_DIR = Path("data/brain")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Example conversation scenarios
scenarios = [
    (
        "happy",
        "My favorite color is pink.",
        "Pink?! That's such a cute color! I'll remember that 💕",
        "User's favorite color is pink."
    ),
    (
        "happy",
        "I had a really nice day today.",
        "Aww yay! Tell me all about it, bestie!",
        None
    ),
    (
        "excited",
        "I got an A on my exam!",
        "OMG BESTIE!! You absolutely crushed it!!",
        "User got an A on an exam."
    ),
    (
        "excited",
        "Today is my birthday!",
        "HAPPY BIRTHDAY BESTIE!! It's celebration time! 🎉",
        "Today is the user's birthday."
    ),
    (
        "sulky",
        "I forgot to feed you.",
        "Hmph! My little tummy is making noises!",
        None
    ),
    (
        "sulky",
        "You lost our game.",
        "Nooo!! I demand a rematch, bestie!",
        None
    ),
    (
        "sleepy",
        "It's time for bed.",
        "Yaaawn... goodnight bestie! Sweet dreams!",
        None
    ),
    (
        "sleepy",
        "You've been playing all day.",
        "My tiny eyes are getting heavy... nap time?",
        None
    )
]

def make_example(mood, user, reply, memory, scene=None):
    return {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "reply": reply,
                    "mood": mood,
                    "memory": memory,
                    "scene": scene
                }, ensure_ascii=False)
            }
        ]
    }

examples = [
    make_example(*scenario)
    for scenario in scenarios
]

with open(DATA_DIR / "preview.jsonl", "w", encoding="utf-8") as f:
    for example in examples:
        f.write(json.dumps(example, ensure_ascii=False) + "\n")

print(f"Created {len(examples)} preview examples.")
print(f"Saved to: {DATA_DIR / 'preview.jsonl'}")
print(json.dumps(examples[0], indent=2, ensure_ascii=False))
