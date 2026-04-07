"""
tools.py
--------
Phase 3: the agent's "hands".

This file has three responsibilities:

  1. Implement each tool as a plain Python function. Each function takes
     keyword arguments and returns a string (or anything JSON-serialisable).
     Returning a string keeps things simple — the LLM will read it as
     the Observation in the ReAct loop.

  2. Describe each tool to the LLM in JSON schema form. The LLM never
     sees our Python code; it only sees these schemas. The quality of
     the `description` field is the single biggest factor in whether
     the agent picks the right tool for a given question.

  3. Expose a TOOL_DISPATCHER dictionary mapping tool names to the
     Python functions, so the planning loop in Phase 4 can do
     `TOOL_DISPATCHER[tool_name](**arguments)` without a giant
     if/elif chain.
"""

import requests


# ----------------------------------------------------------------------
# Tool 1: get_weather
# ----------------------------------------------------------------------
# A FAKE weather lookup. We hard-code a few cities so we don't need a
# weather API key. The point of this tool is to give the agent a clean
# success path it can rely on while you're learning.
# ----------------------------------------------------------------------

_FAKE_WEATHER_DB = {
    "colombo":   {"temp_c": 31, "condition": "humid and sunny", "rain_chance_pct": 10},
    "london":    {"temp_c": 12, "condition": "overcast",        "rain_chance_pct": 65},
    "tokyo":     {"temp_c": 18, "condition": "clear",           "rain_chance_pct": 5},
    "new york":  {"temp_c": 9,  "condition": "windy",           "rain_chance_pct": 20},
    "sydney":    {"temp_c": 24, "condition": "sunny",           "rain_chance_pct": 0},
}


def get_weather(city: str) -> str:
    """Return a short weather report for a known city, or a clear error."""
    key = city.strip().lower()
    if key not in _FAKE_WEATHER_DB:
        return (
            f"No weather data available for '{city}'. "
            f"Known cities: {', '.join(sorted(_FAKE_WEATHER_DB))}."
        )
    data = _FAKE_WEATHER_DB[key]
    return (
        f"{city.title()}: {data['temp_c']}°C, {data['condition']}, "
        f"{data['rain_chance_pct']}% chance of rain."
    )


# ----------------------------------------------------------------------
# Tool 2: search_wikipedia
# ----------------------------------------------------------------------
# A real HTTP call to Wikipedia's free REST API. No key required.
# We wrap it in try/except so a network failure becomes a polite
# string the agent can reason about, instead of a Python traceback.
# ----------------------------------------------------------------------

def search_wikipedia(query: str) -> str:
    """Look up a topic on Wikipedia and return a one-paragraph summary."""
    # Wikipedia's REST summary endpoint expects the page title in the URL.
    # We replace spaces with underscores; for ambiguous queries this is
    # crude but good enough for a learning tool.
    title = query.strip().replace(" ", "_")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}"

    try:
        # A short timeout so a slow network can't wedge the agent loop.
        response = requests.get(url, timeout=10, headers={"User-Agent": "react-agent-tutorial/1.0"})
    except requests.RequestException as exc:
        return f"Wikipedia request failed: {exc}"

    if response.status_code == 404:
        return f"No Wikipedia article found for '{query}'."
    if response.status_code != 200:
        return f"Wikipedia returned HTTP {response.status_code}."

    payload = response.json()
    extract = payload.get("extract")
    if not extract:
        return f"Wikipedia found a page for '{query}' but no summary was available."
    return extract


# ----------------------------------------------------------------------
# Tool 3: calculate
# ----------------------------------------------------------------------
# A SAFE arithmetic evaluator. Never use bare eval() on LLM output —
# the LLM (or a malicious user) could ask it to run arbitrary Python.
# We whitelist the characters that are allowed before evaluating.
# ----------------------------------------------------------------------

_ALLOWED_CALC_CHARS = set("0123456789+-*/().% ")


def calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression and return the result."""
    if not expression or not expression.strip():
        return "Calculator error: empty expression."

    bad_chars = {c for c in expression if c not in _ALLOWED_CALC_CHARS}
    if bad_chars:
        return (
            f"Calculator error: disallowed characters {sorted(bad_chars)}. "
            f"Only digits and + - * / ( ) . % are allowed."
        )

    try:
        # eval is safe HERE because we already verified every character
        # is in the whitelist above. There are no names, no attribute
        # access, no function calls — just arithmetic.
        result = eval(expression, {"__builtins__": {}}, {})
    except Exception as exc:
        return f"Calculator error: {exc}"

    return f"{expression} = {result}"


# ----------------------------------------------------------------------
# Tool schemas — what the LLM actually sees
# ----------------------------------------------------------------------
# Each schema follows the OpenAI "function" tool format, which Gemini's
# compatibility layer also accepts. The `description` fields are
# written in plain English because the LLM reads them like instructions
# from a coworker.
# ----------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Look up the current weather for a city. Use this when the "
                "user asks about temperature, rain, or weather conditions. "
                "Only a small set of cities is supported; if the requested "
                "city is unknown the tool will say so."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'Colombo' or 'New York'.",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_wikipedia",
            "description": (
                "Search Wikipedia for a topic and return a short summary. "
                "Use this when the user asks for facts about a person, "
                "place, event, concept, or anything else likely to have a "
                "Wikipedia page. Do not use it for live data like weather "
                "or current news."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The topic to look up, e.g. 'Sri Lanka' or 'ReAct prompting'.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate a basic arithmetic expression. Supports + - * / "
                "( ) . and %. Use this whenever the user asks for a "
                "calculation, even if it looks simple — do not do mental math."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression, e.g. '(12 + 7) * 3'.",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]


# ----------------------------------------------------------------------
# Dispatcher: maps the name the LLM emits to the Python function we run.
# Phase 4's planning loop will use this to call tools dynamically.
# ----------------------------------------------------------------------

TOOL_DISPATCHER = {
    "get_weather": get_weather,
    "search_wikipedia": search_wikipedia,
    "calculate": calculate,
}


# ----------------------------------------------------------------------
# Smoke test: run `python tools.py` to confirm each tool works on its own,
# completely independent of the LLM. If a tool is broken, fix it here
# before the agent ever sees it.
# ----------------------------------------------------------------------

if __name__ == "__main__":
    print("Phase 3 smoke test\n" + "-" * 30)

    print("[get_weather('Colombo')]")
    print(get_weather("Colombo"))
    print()

    print("[get_weather('Atlantis')]")
    print(get_weather("Atlantis"))
    print()

    print("[search_wikipedia('ReAct prompting')]")
    print(search_wikipedia("ReAct prompting")[:300] + " ...")
    print()

    print("[calculate('(12 + 7) * 3')]")
    print(calculate("(12 + 7) * 3"))
    print()

    print("[calculate('__import__(\"os\").system(\"ls\")')]")
    print(calculate('__import__("os").system("ls")'))
