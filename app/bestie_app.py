
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "brain"))

st.set_page_config(
    page_title="Bestie-gotchi",
    page_icon="🌸",
    layout="centered"
)


@st.cache_resource
def load_brain():
    import chat
    return chat


st.markdown("""
<style>
.stApp {
    background-color: #FFF5F8;
    color: #594653;
}

h1, h2, h3 {
    color: #A85D82 !important;
}

[data-testid="stSidebar"] {
    background-color: #FCE4EC;
}

[data-testid="stChatMessage"] {
    background-color: #FFFFFF;
    border: 1px solid #F3D6E3;
    border-radius: 18px;
    margin-bottom: 10px;
}

[data-testid="stChatMessage"] p {
    color: #594653;
}

.stButton button {
    background-color: #E9B5CC;
    color: #594653;
    border-radius: 15px;
    border: none;
}
</style>
""", unsafe_allow_html=True)


with st.spinner("Waking up your bestie..."):
    brain = load_brain()


if "messages" not in st.session_state:
    st.session_state.messages = []

if "mood" not in st.session_state:
    st.session_state.mood = brain.current_mood


MOOD_EMOJIS = {
    "happy": "😊",
    "excited": "✨",
    "sulky": "🥺",
    "sleepy": "💤"
}


st.markdown(
    "<h1 style='text-align:center;'>🌸 Bestie-gotchi</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; color:#A85D82;'>"
    "Your little AI companion ♡</p>",
    unsafe_allow_html=True
)


character = st.container()
conversation = st.container()


with st.sidebar:
    st.header("💌 Memories")
    st.caption("Little things your bestie remembers.")
    memory_panel = st.empty()


user_input = st.chat_input("Talk to your bestie...")


if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.spinner("Bestie is thinking..."):
        result = brain.chat(user_input)

    st.session_state.mood = result["mood"]

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["reply"]
    })


with character:
    mood = st.session_state.mood

    image_path = ROOT / "assets" / "moods" / f"{mood}.png"

    left, center, right = st.columns([1, 2, 1])

    with center:
        st.image(str(image_path), width="stretch")

    st.markdown(
        f"<h3 style='text-align:center;'>"
        f"{MOOD_EMOJIS.get(mood, '')} "
        f"{mood.capitalize()}</h3>",
        unsafe_allow_html=True
    )

    st.divider()


with conversation:
    if not st.session_state.messages:
        with st.chat_message("assistant", avatar="🌸"):
            st.write("Hiii bestie! How was your day? ♡")

    for message in st.session_state.messages:
        avatar = "🌸" if message["role"] == "assistant" else "👤"

        with st.chat_message(message["role"], avatar=avatar):
            st.write(message["content"])


with memory_panel.container():
    if brain.memories:
        for memory in brain.memories:
            st.markdown(f"🌷 {memory}")
    else:
        st.caption("No memories yet. Let's make some!")
