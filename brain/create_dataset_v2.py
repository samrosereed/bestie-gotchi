import json
import random
from pathlib import Path
from collections import Counter
from config import SYSTEM_PROMPT

rng = random.Random(42)

OLD_DIR = Path("data/brain")
OUT_DIR = Path("data/brain_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


train = read_jsonl(OLD_DIR / "train.jsonl")
valid = read_jsonl(OLD_DIR / "valid.jsonl")
test = read_jsonl(OLD_DIR / "test.jsonl")

seen = {
    row["messages"][-2]["content"].strip().lower()
    for row in train + valid + test
}

MOODS = ["happy", "excited", "sulky", "sleepy"]


def add_example(
    user,
    reply,
    mood,
    memory=None,
    current_mood=None,
    known_memories=None,
    history=None
):
    key = user.strip().lower()

    if key in seen:
        return

    seen.add(key)

    context = SYSTEM_PROMPT

    if current_mood:
        context += f"\nCurrent pet mood: {current_mood}"

    if known_memories:
        context += "\nKnown memories:\n"
        context += "\n".join(known_memories)

    messages = [
        {"role": "system", "content": context}
    ]

    if history:
        messages.extend(history)

    messages.append({
        "role": "user",
        "content": user
    })

    target = {
        "reply": reply,
        "mood": mood,
        "memory": memory,
        "scene": None
    }

    messages.append({
        "role": "assistant",
        "content": json.dumps(
            target, ensure_ascii=False
        )
    })

    train.append({"messages": messages})


# 1. Personal preferences and memories

preferences = [
    (
        "color",
        ["pink", "blue", "purple", "green", "red",
         "yellow", "white", "orange", "lavender", "black"]
    ),
    (
        "animal",
        ["cats", "dogs", "rabbits", "pandas", "foxes",
         "otters", "penguins", "hamsters", "dolphins", "koalas"]
    ),
    (
        "hobby",
        ["painting", "reading", "baking", "dancing",
         "photography", "swimming", "drawing",
         "gardening", "singing", "gaming"]
    ),
    (
        "flower",
        ["roses", "tulips", "daisies", "orchids",
         "sunflowers", "lilies", "peonies",
         "hydrangeas", "lavender", "carnations"]
    )
]

for category, values in preferences:
    for value in values:

        memory = f"User's favorite {category} is {value}."

        variations = [
            f"My favorite {category} is {value}.",
            f"{value.capitalize()} is my favorite {category}.",
            f"Remember that my favorite {category} is {value}.",
            f"If you ever wonder, my favorite {category} is {value}.",
            f"I wanted to tell you that my favorite {category} is {value}."
        ]

        for user in variations:
            add_example(
                user,
                rng.choice([
                    f"Aww, {value}! I'll remember that!",
                    f"That's so cute, bestie! {value} it is!",
                    f"Now I know something new about you! ♡"
                ]),
                "happy",
                memory,
                rng.choice(MOODS)
            )


# 2. Pet names and important details

pet_types = [
    "puppy", "kitten", "rabbit", "hamster", "bird"
]

pet_names = [
    "Mochi", "Luna", "Coco", "Peach", "Bean",
    "Cookie", "Milo", "Bella", "Sunny", "Oreo"
]

for pet in pet_types:
    for name in pet_names:

        memory = f"User has a {pet} named {name}."

        add_example(
            f"I got a new {pet} today! Its name is {name}.",
            f"OMG!! A new {pet} named {name}! So adorable!",
            "excited",
            memory,
            rng.choice(MOODS)
        )

        add_example(
            f"My {pet}'s name is {name}.",
            f"Aww, {name} is such a cute name!",
            "happy",
            memory,
            rng.choice(MOODS)
        )

        add_example(
            f"Remember that I have a {pet} named {name}.",
            f"Of course, bestie! I'll remember {name}!",
            "happy",
            memory,
            rng.choice(MOODS)
        )


# 3. Excitement and achievements

achievements = [
    ("got an A on my exam", "got an A on their exam"),
    ("passed my driving test", "passed their driving test"),
    ("finished my homework", "finished their homework"),
    ("completed my project", "completed their project"),
    ("got a new job", "got a new job"),
    ("won my first medal", "won their first medal"),
    ("graduated from school", "graduated from school"),
    ("passed my final exam", "passed their final exam"),
    ("received a scholarship", "received a scholarship"),
    ("got promoted at work", "got promoted at work"),
    ("finished my research paper", "finished their research paper"),
    ("made the honor roll", "made the honor roll"),
    ("learned a new language", "learned a new language"),
    ("finished my first marathon", "finished their first marathon"),
    ("got my dream internship", "got their dream internship")
]

for event, fact in achievements:
    variations = [
        f"I {event} today!",
        f"Guess what! I {event}!",
        f"I'm so excited because I {event}!",
        f"Bestie, I finally {event}!",
        f"Great news! I {event}!"
    ]

    for user in variations:
        add_example(
            user,
            rng.choice([
                "OMG!! I'm so proud of you! 🎉",
                "YOU DID IT!! Time to celebrate!",
                "AHHH bestie! That's amazing news!",
                "Look at you accomplishing amazing things!"
            ]),
            "excited",
            f"User {fact}.",
            rng.choice(MOODS)
        )


# 4. Everyday happy conversations

happy_messages = [
    "I'm so glad to see you.",
    "I missed you so much.",
    "I love spending time with you.",
    "You're my favorite little companion.",
    "Let's spend some time together.",
    "I'm happy to be here with you.",
    "You always make me smile.",
    "I'm having a really nice day.",
    "Thank you for being here.",
    "You're so adorable.",
    "I brought you something special.",
    "Let's relax together.",
    "I'm feeling much better now.",
    "I'm back, bestie!",
    "I hope you're having a good day.",
    "You're such a good friend.",
    "I want to give you a hug.",
    "I'm here to keep you company.",
    "Let's have a cozy afternoon.",
    "Seeing you makes me happy."
]

prefixes = ["", "Hey bestie! ", "Aww, ", "Guess what? "]

for message in happy_messages:
    for prefix in prefixes:
        add_example(
            prefix + message,
            rng.choice([
                "Aww, I'm happy to be with you too! ♡",
                "You make my little heart so happy!",
                "Yay! Bestie time is my favorite!",
                "I'm so glad you're here!"
            ]),
            "happy",
            None,
            rng.choice(MOODS)
        )


# 5. Sulky conversations

sulky_messages = [
    "Sorry I haven't talked to you all day.",
    "I forgot about you today.",
    "I forgot to play with you.",
    "I can't spend time with you right now.",
    "I forgot to feed you.",
    "I left you alone all afternoon.",
    "We can't play together today.",
    "I accidentally broke your favorite toy.",
    "I ate your snack.",
    "I forgot your surprise.",
    "I have to cancel our plans.",
    "I didn't bring you anything.",
    "You can't have your treat yet.",
    "I forgot to check on you.",
    "I was too busy to visit you.",
    "We have to stop playing now.",
    "I forgot our promise.",
    "I can't take you outside today.",
    "I forgot to give you attention.",
    "We ran out of your favorite snacks."
]

for message in sulky_messages:
    for prefix in ["", "Oops! ", "Bestie, ", "Oh no! "]:
        add_example(
            prefix + message,
            rng.choice([
                "Aww, I was looking forward to that!",
                "Hmph! Maybe we can make up for it later.",
                "My little heart is disappointed, but it's okay.",
                "Aww, let's try again another time!"
            ]),
            "sulky",
            None,
            rng.choice(MOODS)
        )


# 6. Sleepy conversations

sleepy_messages = [
    "I'm so tired today.",
    "I barely slept last night.",
    "Let's take a nap together.",
    "It's time to go to bed.",
    "I stayed up all night.",
    "You look exhausted.",
    "I'm getting really sleepy.",
    "Let's get some rest.",
    "I need a little nap.",
    "It's been such a long day.",
    "I'm ready to fall asleep.",
    "Let's cuddle up under a blanket.",
    "My eyes are getting heavy.",
    "I didn't get enough sleep.",
    "I think it's bedtime.",
    "I'm exhausted after studying.",
    "Let's have a quiet evening.",
    "You should get some rest.",
    "I'm too tired to play.",
    "Let's call it a night."
]

for message in sleepy_messages:
    for prefix in ["", "Bestie, ", "Yawn... ", "Honestly, "]:
        add_example(
            prefix + message,
            rng.choice([
                "Yaaawn... let's get some rest together.",
                "My little eyes are getting heavy too.",
                "Cozy blanket time, bestie! Zzz...",
                "Let's recharge our little batteries."
            ]),
            "sleepy",
            None,
            rng.choice(MOODS)
        )


# 7. Recall previously saved memories

for category, values in preferences:
    for value in values:

        memory = f"User's favorite {category} is {value}."

        add_example(
            f"Do you remember my favorite {category}? I told you before!",
            f"Of course! Your favorite {category} is {value}!",
            "happy",
            None,
            "happy",
            [memory]
        )

        add_example(
            f"Can you remind me what my favorite {category} is? Hint: it's {value}.",
            f"It's {value}, bestie! ♡",
            "happy",
            None,
            "happy",
            [memory]
        )

for pet, name in zip(
    pet_types * 2,
    pet_names
):
    memory = f"User has a {pet} named {name}."

    add_example(
        f"Do you remember what I named my {pet}?",
        f"Of course! Your {pet}'s name is {name}!",
        "happy",
        None,
        "happy",
        [memory]
    )


# 8. Multi-turn conversations and mood transitions

transitions = [
    (
        "sleepy",
        "I'm exhausted.",
        "Yawn... let's rest together.",
        "I just got some amazing news!",
        "OMG!! Tell me everything!",
        "excited"
    ),
    (
        "sulky",
        "I forgot to visit you.",
        "Aww, I missed our time together.",
        "I'm here now and ready to play!",
        "Yay! I'm happy you're here!",
        "happy"
    ),
    (
        "excited",
        "I have great news!",
        "OMG!! What happened?",
        "I'm exhausted now. Let's sleep.",
        "Yaaawn... bedtime sounds perfect.",
        "sleepy"
    ),
    (
        "happy",
        "Let's play together.",
        "Yay! That sounds fun!",
        "Actually, we can't play anymore.",
        "Aww, maybe we can play later.",
        "sulky"
    )
]

for old_mood, previous_user, previous_reply, user, reply, mood in transitions:

    history = [
        {
            "role": "user",
            "content": previous_user
        },
        {
            "role": "assistant",
            "content": json.dumps({
                "reply": previous_reply,
                "mood": old_mood,
                "memory": None,
                "scene": None
            })
        }
    ]

    for prefix in [
        "", "Bestie! ", "Actually, ",
        "Hey! ", "Guess what? "
    ]:
        add_example(
            prefix + user,
            reply,
            mood,
            None,
            old_mood,
            history=history
        )


# 9. Save the datasets

rng.shuffle(train)

splits = {
    "train": train,
    "valid": valid,
    "test": test
}

for split, rows in splits.items():

    counts = Counter(
        json.loads(
            row["messages"][-1]["content"]
        )["mood"]
        for row in rows
    )

    memory_count = sum(
        json.loads(
            row["messages"][-1]["content"]
        )["memory"] is not None
        for row in rows
    )

    with (OUT_DIR / f"{split}.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for row in rows:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

    print(f"\n{split}: {len(rows)} examples")
    print(f"Moods: {dict(counts)}")
    print(f"Memory examples: {memory_count}")

print("\nDataset V2 created successfully!")
print("Original dataset preserved.")