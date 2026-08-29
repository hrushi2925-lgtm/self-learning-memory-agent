"""
Minimal Self-Learning Agent
----------------------------
A simple chatbot that remembers facts across conversations using a JSON file
as its memory store. No training involved — the "learning" comes from the
agent deciding what's worth remembering and recalling it later.

Setup:
    pip install openai

    Set your Groq API key as an environment variable:
        export GROQ_API_KEY="gsk_..."   (Mac/Linux)
        set GROQ_API_KEY=gsk_...        (Windows, same terminal session)

Run:
    python memory_agent.py
"""

import json
import os
from openai import OpenAI

MEMORY_FILE = "memory.json"
MODEL = "openai/gpt-oss-20b"  # fast + free on Groq (llama-3.1-8b-instant was deprecated)

# Groq's API is OpenAI-compatible — we just point the OpenAI SDK at Groq's URL
client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)


# ---------- Memory storage ----------

def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return []
    with open(MEMORY_FILE, "r") as f:
        return json.load(f)


def save_memory(memories):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memories, f, indent=2)


def add_memory(text, memories):
    memories.append({"text": text})
    save_memory(memories)


# ---------- Retrieval (simple keyword overlap for now) ----------
# Upgrade path: replace this with ChromaDB embeddings for semantic search.

def retrieve_relevant(query, memories, top_k=5):
    if not memories:
        return []
    query_words = set(query.lower().split())
    scored = []
    for m in memories:
        mem_words = set(m["text"].lower().split())
        overlap = len(query_words & mem_words)
        scored.append((overlap, m["text"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [text for score, text in scored[:top_k] if score > 0]


# ---------- The two LLM calls: respond, and decide what to remember ----------

def generate_response(user_message, relevant_memories):
    memory_context = ""
    if relevant_memories:
        memory_context = "Relevant things you remember about the user:\n" + \
            "\n".join(f"- {m}" for m in relevant_memories)

    system_prompt = f"""You are a helpful assistant with persistent memory.
{memory_context}
Use these memories naturally if relevant. Don't mention that you're "recalling" or "retrieving" anything."""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


def extract_memory_worthy_fact(user_message, assistant_reply):
    """Ask the LLM if anything from this exchange is worth remembering long-term."""
    prompt = f"""Below is a conversation exchange.

User: {user_message}
Assistant: {assistant_reply}

Is there a durable fact about the user worth remembering for future conversations
(preferences, personal details, ongoing projects, etc)? Ignore small talk,
one-off questions, or anything not durable.

Respond with ONLY the fact as a single short sentence, or respond with exactly: NONE
"""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    fact = response.choices[0].message.content.strip()
    return None if fact.upper() == "NONE" else fact


# ---------- Main loop ----------

def main():
    memories = load_memory()
    print("Self-learning agent ready. Type 'quit' to exit.\n")

    while True:
        user_message = input("You: ").strip()
        if user_message.lower() in ("quit", "exit"):
            break

        relevant = retrieve_relevant(user_message, memories)
        reply = generate_response(user_message, relevant)
        print(f"Agent: {reply}\n")

        fact = extract_memory_worthy_fact(user_message, reply)
        if fact:
            add_memory(fact, memories)
            print(f"[remembered: {fact}]\n")


if __name__ == "__main__":
    main()
