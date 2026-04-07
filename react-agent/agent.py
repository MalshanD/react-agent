"""
agent.py
--------
Phase 5: the ReAct planning loop, now with short-term memory.

What changed since Phase 4
--------------------------
Phase 4's `run_agent(user_message)` rebuilt the messages list from
scratch on every call, so the agent had no recollection of previous
turns. Phase 5 promotes the loop into a `ReactAgent` class that owns
the messages list as instance state. Each call to `chat()` appends to
that list instead of replacing it, which is exactly how ChatGPT-style
multi-turn memory works.

We also added `_trim_history()` which keeps the running message log
bounded so a long conversation can't blow past Gemini's context window.
The system prompt is always preserved; only the oldest user/assistant
turns get dropped when the buffer gets too big.
"""

import json
import time
from typing import Any

from openai import OpenAI

from config import (
    GROQ_API_KEY,
    GROQ_BASE_URL,
    MODEL_NAME,
    TEMPERATURE,
    SYSTEM_PROMPT,
    MAX_ITERATIONS,
)
from tools import TOOL_SCHEMAS, TOOL_DISPATCHER
from memory import AgentMemory


if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is missing. Get a free key at "
        "https://console.groq.com/keys (no card required), then put "
        "GROQ_API_KEY=gsk_... in your .env file."
    )

# Hard cap on the number of non-system messages we keep. 40 is plenty
# for normal conversations and well under Gemini's context window even
# when each message is fairly long. When we exceed it, the oldest
# non-system messages get dropped.
MAX_HISTORY_MESSAGES = 40


# ----------------------------------------------------------------------
# Tool dispatch helper (unchanged from Phase 4).
# ----------------------------------------------------------------------

def _execute_tool(tool_name: str, raw_arguments: str) -> str:
    """Look up `tool_name` in the dispatcher and call it safely."""
    if tool_name not in TOOL_DISPATCHER:
        return f"Tool error: unknown tool '{tool_name}'."

    try:
        arguments = json.loads(raw_arguments) if raw_arguments else {}
    except json.JSONDecodeError as exc:
        return f"Tool error: could not parse arguments as JSON ({exc})."

    try:
        return TOOL_DISPATCHER[tool_name](**arguments)
    except TypeError as exc:
        return f"Tool error: bad arguments for {tool_name} ({exc})."
    except Exception as exc:
        return f"Tool error: {tool_name} crashed ({exc})."


# ----------------------------------------------------------------------
# The agent itself, as a class so it can hold conversation state.
# ----------------------------------------------------------------------

class ReactAgent:
    """
    A ReAct agent with persistent short-term memory.

    Create one instance per user / per conversation. Call `chat()` once
    per user message; the agent will run as many internal Thought ->
    Action -> Observation cycles as it needs and return the final text.

    Example
    -------
    >>> agent = ReactAgent()
    >>> agent.chat("What is the weather in Colombo?")
    'Colombo is 31C and humid...'
    >>> agent.chat("What temperature did you just say?")  # remembers!
    '31 degrees Celsius.'
    """

    def __init__(
        self,
        verbose: bool = True,
        memory: AgentMemory | None = None,
    ) -> None:
        self.client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)
        self.verbose = verbose

        # Optional long-term memory. Pass one in to give the agent
        # persistent recall across program restarts; pass None to run
        # with short-term memory only.
        self.memory = memory

        # The persistent message log. The system prompt is always at
        # index 0. Everything after that grows turn by turn.
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(self, user_message: str) -> str:
        """Process one user message and return the agent's final reply."""
        # If we have a long-term memory store, retrieve any facts that
        # look relevant to this message and temporarily splice them
        # into the system prompt for this turn. We rebuild the system
        # message each call so that memories from earlier turns do not
        # stack up forever.
        if self.memory is not None:
            context = self.memory.get_context_for_prompt(user_message)
            self.messages[0] = {
                "role": "system",
                "content": SYSTEM_PROMPT + context,
            }

        self.messages.append({"role": "user", "content": user_message})
        self._trim_history()

        for iteration in range(1, MAX_ITERATIONS + 1):
            if self.verbose:
                print(f"\n--- iteration {iteration} ---")

            response = self.client.chat.completions.create(
                model=MODEL_NAME,
                temperature=TEMPERATURE,
                messages=self.messages,
                tools=TOOL_SCHEMAS,
            )
            assistant_msg = response.choices[0].message
            tool_calls = assistant_msg.tool_calls or []

            # No tool calls -> the model gave a final answer.
            if not tool_calls:
                final_answer = assistant_msg.content or ""
                # IMPORTANT: store the final answer in history so the
                # next chat() call can reference it.
                self.messages.append({
                    "role": "assistant",
                    "content": final_answer,
                })
                # Persist a compact record of this turn to long-term
                # memory so it survives program restarts.
                if self.memory is not None:
                    self.memory.store(
                        f"User asked: {user_message}\n"
                        f"Agent answered: {final_answer}"
                    )
                if self.verbose:
                    print(f"[final answer] {final_answer}")
                return final_answer

            # Otherwise: store the assistant's tool-call message...
            self.messages.append({
                "role": "assistant",
                "content": assistant_msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            })

            # ...and run each tool, appending its observation.
            for tc in tool_calls:
                tool_name = tc.function.name
                raw_args = tc.function.arguments

                if self.verbose:
                    print(f"[thought->action] calling {tool_name}({raw_args})")

                observation = _execute_tool(tool_name, raw_args)

                if self.verbose:
                    print(f"[observation] {observation}")

                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tool_name,
                    "content": observation,
                })

        # Iteration cap reached without a clean final answer.
        if self.verbose:
            print(f"[stop] hit MAX_ITERATIONS={MAX_ITERATIONS}")
        fallback = (
            f"I was unable to finish within {MAX_ITERATIONS} reasoning steps. "
            f"Please try a simpler question or break it into parts."
        )
        self.messages.append({"role": "assistant", "content": fallback})
        return fallback

    def reset(self) -> None:
        """Wipe the conversation history but keep the system prompt."""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # ------------------------------------------------------------------
    # Internal: keep the message log from growing without bound.
    # ------------------------------------------------------------------

    def _trim_history(self) -> None:
        """
        Drop the oldest non-system messages once the log exceeds
        MAX_HISTORY_MESSAGES. The system prompt at index 0 is always
        kept. We trim from the front (oldest first) because recent
        context matters more than ancient context.

        Note: in production you would summarise the dropped messages
        with an extra LLM call instead of throwing them away. We're
        keeping it simple here.
        """
        # +1 because the system prompt occupies one slot.
        max_total = MAX_HISTORY_MESSAGES + 1
        if len(self.messages) <= max_total:
            return

        overflow = len(self.messages) - max_total
        # Drop messages 1..1+overflow, keep system prompt and recent tail.
        # Be careful never to leave a stray `tool` message at the start
        # of the post-system slice — it has no matching assistant turn.
        new_tail = self.messages[1 + overflow:]
        while new_tail and new_tail[0].get("role") == "tool":
            new_tail.pop(0)
        self.messages = [self.messages[0]] + new_tail


# ----------------------------------------------------------------------
# Backwards-compatible helper: lets old Phase 4 code keep working.
# ----------------------------------------------------------------------

def run_agent(user_message: str, verbose: bool = True) -> str:
    """One-shot wrapper that creates a fresh agent every call."""
    return ReactAgent(verbose=verbose).chat(user_message)


# ----------------------------------------------------------------------
# Smoke test for Phase 5: prove that follow-up questions actually work.
# ----------------------------------------------------------------------

if __name__ == "__main__":
    # Phase 6 smoke test: show that long-term memory persists across
    # fresh agent instances (i.e. across "program restarts").
    mem = AgentMemory()
    print(f"[memory] starting with {mem.size()} stored facts")

    agent = ReactAgent(verbose=True, memory=mem)

    print("\n" + "=" * 60)
    first_q = "My favourite city is Colombo. Please remember that."
    print(f"You: {first_q}")
    print(f"\nAgent: {agent.chat(first_q)}")

    time.sleep(5)

    # Throw away the in-memory conversation state by making a brand
    # new agent. The only thing that carries over is the on-disk
    # ChromaDB store.
    print("\n--- simulating program restart ---")
    fresh_agent = ReactAgent(verbose=True, memory=mem)

    print("\n" + "=" * 60)
    follow_up = "What city did I say was my favourite?"
    print(f"You: {follow_up}")
    print(f"\nAgent: {fresh_agent.chat(follow_up)}")

    print("\n" + "=" * 60)
    print(f"[memory] now contains {mem.size()} stored facts")
