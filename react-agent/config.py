"""
config.py
---------
Central configuration constants for the ReAct agent.

Why Groq via the OpenAI-compatible endpoint?
--------------------------------------------
Groq hosts fast open-source models (Llama 3.3 70B, Llama 3.1 8B, etc.)
behind an OpenAI-compatible REST API. That means the `openai` Python
SDK we already installed works unchanged — we just point it at Groq's
base URL and pick a model name. No new dependencies.

The free tier is generous: ~30 requests/minute and 14,400/day with no
credit card required. Sign up at https://console.groq.com/keys using
Google or GitHub SSO and copy your key (it starts with `gsk_`).
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API credentials ---------------------------------------------------
# Get a free key at https://console.groq.com/keys (no card required).
GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")

# --- Model settings ----------------------------------------------------
# Groq's OpenAI-compatible endpoint.
GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"

# llama-3.3-70b-versatile is Groq's best general-purpose model for
# ReAct-style tool calling. If you ever bump into per-minute limits,
# switch to "llama-3.1-8b-instant" which has even higher RPM.
MODEL_NAME: str = "llama-3.3-70b-versatile"
TEMPERATURE: float = 0.2  # lower = more deterministic tool selection

# --- Loop safety -------------------------------------------------------
MAX_ITERATIONS: int = 10

# --- System prompt -----------------------------------------------------
SYSTEM_PROMPT: str = (
    "You are a helpful research assistant that follows the ReAct pattern: "
    "Reason, Act, Observe. "
    "When a question requires fresh information or computation, call one "
    "of the available tools. When you have enough information, give a "
    "concise final answer in plain English. "
    "Never invent tool results. If a tool fails, explain the failure "
    "to the user and try a different approach if possible."
)
