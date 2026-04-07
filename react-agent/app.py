"""
app.py
------
Streamlit chat interface for the ReAct agent.

Run with:
    streamlit run app.py

What you get
------------
A browser-based chat app with:
  * message bubbles for the whole conversation
  * an expander under every agent reply that shows the internal
    "thought -> action -> observation" trace (so you can see what
    tools were called and what they returned)
  * a sidebar that displays the current model name, long-term memory
    size, and buttons to reset the conversation or wipe memory

The agent itself is imported unchanged from agent.py. Streamlit only
adds a thin presentation layer; all the real logic still lives in
ReactAgent and AgentMemory.
"""

import contextlib
import io

import streamlit as st

from agent import ReactAgent
from memory import AgentMemory
from config import MODEL_NAME


# ----------------------------------------------------------------------
# Page config. Must be the first Streamlit call on every run.
# ----------------------------------------------------------------------

st.set_page_config(
    page_title="ReAct Agent",
    page_icon="🤖",
    layout="wide",
)


# ----------------------------------------------------------------------
# Session state. Streamlit reruns the whole script every interaction,
# so anything that must persist across reruns goes in st.session_state.
# We only want ONE agent and ONE memory per user session; the `if not in`
# guard prevents them from being rebuilt on every rerun.
# ----------------------------------------------------------------------

if "memory" not in st.session_state:
    st.session_state.memory = AgentMemory()

if "agent" not in st.session_state:
    st.session_state.agent = ReactAgent(
        verbose=True,
        memory=st.session_state.memory,
    )

if "display_history" not in st.session_state:
    # This is SEPARATE from agent.messages. agent.messages contains
    # tool-call JSON blobs the user would not want to see; display_history
    # is just what we render as speech bubbles.
    st.session_state.display_history: list[dict] = []


# ----------------------------------------------------------------------
# Sidebar: metadata and control buttons.
# ----------------------------------------------------------------------

with st.sidebar:
    st.header("Agent status")

    st.markdown(f"**Model**\n\n`{MODEL_NAME}`")
    st.markdown(
        f"**Long-term memories**\n\n{st.session_state.memory.size()} facts on disk"
    )
    st.markdown(
        f"**Short-term messages**\n\n{len(st.session_state.agent.messages)} in current chat"
    )

    st.divider()

    if st.button("🔄 Reset conversation", use_container_width=True):
        # Clear short-term memory only. Long-term memory on disk is safe.
        st.session_state.agent.reset()
        st.session_state.display_history = []
        st.rerun()

    if st.button("🗑️ Wipe long-term memory", use_container_width=True):
        st.session_state.memory.wipe()
        st.rerun()

    st.divider()

    st.caption(
        "Built by following the *Building a ReAct AI Agent* report. "
        "Tools: weather, Wikipedia, calculator. "
        "Long-term memory via ChromaDB."
    )


# ----------------------------------------------------------------------
# Main chat panel.
# ----------------------------------------------------------------------

st.title("🤖 ReAct Agent")
st.caption(
    "A hand-rolled Reasoning + Acting agent. "
    "Ask it about weather in a few cities, do some maths, look things up on Wikipedia, "
    "or tell it facts about yourself and watch them persist across reloads."
)

# Render every message that has happened so far. Streamlit clears the
# page on each rerun, so we have to redraw the full history every time.
for msg in st.session_state.display_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        trace = msg.get("trace", "")
        if trace.strip():
            with st.expander("🧠 Show reasoning trace"):
                st.code(trace, language="text")


# The chat_input widget always sits at the bottom of the page and
# returns the text only on the run where the user actually submitted.
user_input = st.chat_input("Ask me anything...")

if user_input:
    # 1. Record and display the user's message immediately so they
    #    see their own words echoed while the agent thinks.
    st.session_state.display_history.append(
        {"role": "user", "content": user_input, "trace": ""}
    )
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Run the agent. We capture stdout so the verbose
    #    "[thought->action]" prints become a string we can show inside
    #    a Streamlit expander instead of dumping to the terminal.
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            trace_buffer = io.StringIO()
            try:
                with contextlib.redirect_stdout(trace_buffer):
                    reply = st.session_state.agent.chat(user_input)
            except Exception as exc:
                reply = f"⚠️ **{type(exc).__name__}:** {exc}"
            trace_text = trace_buffer.getvalue()

        st.markdown(reply)

        if trace_text.strip():
            with st.expander("🧠 Show reasoning trace"):
                st.code(trace_text, language="text")

    # 3. Persist this turn so it redraws correctly on the next rerun.
    st.session_state.display_history.append(
        {"role": "assistant", "content": reply, "trace": trace_text}
    )
