"""
main.py
-------
Final phase: the interactive command-line interface for the ReAct agent.

What this file does
-------------------
It creates one AgentMemory (persistent, on disk) and one ReactAgent
(with short-term memory), then runs a read-eval-print loop so you can
have a real multi-turn conversation with the agent.

Slash commands
--------------
/quit    exit the program
/reset   clear short-term memory (but keep long-term memory on disk)
/memory  show how many facts are stored in long-term memory
/quiet   toggle the verbose 'thought -> action -> observation' trace
/help    show this list

Everything else you type is sent to the agent.
"""

from memory import AgentMemory
from agent import ReactAgent


HELP_TEXT = """\
Commands:
  /quit    exit the program
  /reset   clear the current conversation (keeps long-term memory)
  /memory  show the number of facts stored in long-term memory
  /quiet   toggle the verbose reasoning trace on/off
  /help    show this help text
"""


def main() -> None:
    print("=" * 60)
    print(" ReAct Agent  -  type /help for commands, /quit to exit")
    print("=" * 60)

    # One persistent memory store. Every fresh run of main.py reuses
    # the same ./chroma_db/ directory, so the agent remembers things
    # you told it in previous sessions.
    memory = AgentMemory()
    print(f"[memory] loaded with {memory.size()} stored facts")

    # One agent instance for the whole session. Short-term memory
    # lives inside it; long-term memory is the shared store above.
    agent = ReactAgent(verbose=True, memory=memory)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl+D on Linux/macOS, Ctrl+C on Windows
            print("\n[exit] goodbye!")
            return

        if not user_input:
            continue

        # ---- slash-command handling ----------------------------------
        if user_input.startswith("/"):
            command = user_input.lower()
            if command in ("/quit", "/exit"):
                print("[exit] goodbye!")
                return
            if command == "/help":
                print(HELP_TEXT)
                continue
            if command == "/reset":
                agent.reset()
                print("[reset] short-term memory cleared.")
                continue
            if command == "/memory":
                print(f"[memory] {memory.size()} stored facts.")
                continue
            if command == "/quiet":
                agent.verbose = not agent.verbose
                state = "on" if agent.verbose else "off"
                print(f"[quiet] verbose reasoning trace is now {state}.")
                continue
            print(f"[error] unknown command '{user_input}'. Try /help.")
            continue

        # ---- normal message ------------------------------------------
        try:
            reply = agent.chat(user_input)
        except Exception as exc:
            print(f"[error] {type(exc).__name__}: {exc}")
            print("       (the agent is still alive, try again)")
            continue

        print(f"\nAgent: {reply}")


if __name__ == "__main__":
    main()
