# React Agent (from-scratch ReAct implementation)

A hand-rolled ReAct agent built by following the architectural report
*Building a ReAct AI Agent* (Malshan, SLIIT, April 2026). No
LangChain, no LangGraph — just Python, the OpenAI SDK, and ChromaDB.

## Setup (Python 3.14, pip 25.2)

```powershell
# 1. Create a virtual environment
python -m venv venv

# 2. Activate it (Windows PowerShell)
venv\Scripts\Activate.ps1
# (macOS / Linux)
# source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your OpenAI key
copy .env.example .env
# then edit .env and paste your real key

# 5. Run the agent
python main.py
```

## Project layout

| File | Purpose |
| ---- | ------- |
| `config.py` | Model name, system prompt, iteration cap, API key loader |
| `tools.py`  | Tool functions + JSON schemas the LLM sees |
| `agent.py`  | The ReAct planning loop |
| `memory.py` | ChromaDB long-term memory wrapper |
| `main.py`   | CLI entry point (`You: ` prompt) |

Each module is small enough to read in one sitting. Start with
`agent.py` if you want to understand the loop.
