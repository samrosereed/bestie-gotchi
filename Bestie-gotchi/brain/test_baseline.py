from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from config import MODEL_ID, SYSTEM_PROMPT

model, tokenizer = load(MODEL_ID)

messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    },
    {
        "role": "user",
        "content": "I finally finished my final exam today!"
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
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

print("\nBASELINE MODEL RESPONSE:\n")
print(response)
