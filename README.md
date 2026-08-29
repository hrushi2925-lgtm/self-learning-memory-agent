# Self-Learning Memory Agent

A conversational AI agent that builds and updates its own long-term memory across sessions — without any model training or fine-tuning.

## What it does

Most chatbots forget everything the moment a conversation ends. This agent doesn't. It:
1. Talks to you using an LLM (via Groq's free API)
2. After every exchange, decides for itself whether anything is worth remembering
3. Saves durable facts to a local memory store (`memory.json`)
4. Retrieves relevant memories in future conversations — even after restarting the program

This means the agent's knowledge about you grows over time, purely through interaction, without retraining any neural network.

## How it works

```
User message
    ↓
Search memory.json for relevant past facts (keyword overlap)
    ↓
Inject those facts into the system prompt
    ↓
LLM generates a response using that context
    ↓
LLM is asked: "was anything here worth remembering?"
    ↓
If yes → save it to memory.json for next time
```

## Tech stack

- **Python** — core logic
- **Groq API** (OpenAI-compatible) — free LLM inference
- **JSON file** — simple persistent memory store
- **openai Python SDK** — used as the client library, pointed at Groq's endpoint

## Setup

```bash
pip install openai
```

Get a free API key from [console.groq.com](https://console.groq.com) (no credit card required).

```bash
export GROQ_API_KEY="your-key-here"   # Mac/Linux
set GROQ_API_KEY=your-key-here        # Windows
python memory_agent.py
```

## Example

```
You: I'm learning to build AI agents, and my name is Vaishnavi
Agent: Nice to meet you, Vaishnavi! ...
[remembered: Vaishnavi is learning to build AI agents.]

--- restart the program ---

You: what's my name?
Agent: Your name is Vaishnavi!
```

## Why this matters

This is a lightweight demonstration of a pattern used in production AI products (like persistent memory in modern chat assistants): separating the "brain" (the LLM, stateless by default) from a "memory" (a simple external store) so the two work together to create the illusion of continuous learning.

## Possible upgrades

- Replace keyword-overlap retrieval with semantic search (ChromaDB embeddings)
- Add memory categories (preferences vs. facts vs. tasks)
- Add commands to view, edit, or delete stored memories
- Add memory decay for facts that are no longer relevant
