"""
memory.py
---------
Phase 6: long-term memory backed by ChromaDB.

What is a vector database?
--------------------------
Regular databases let you search by exact keyword ("WHERE name = 'bob'").
A vector database lets you search by *meaning*. When you store a piece
of text, ChromaDB runs it through an embedding model that converts the
text into a long list of floating-point numbers (a "vector"). Sentences
that mean similar things end up with similar vectors. Later, when you
search with a query, ChromaDB embeds the query the same way and returns
the stored items whose vectors are nearest to it.

This is why the agent can store "User prefers window seats on flights"
and later answer the question "What kind of airplane seating does the
user like?" — even though the two sentences share only one word.

ChromaDB runs entirely locally. Data is written to ./chroma_db/ as a
SQLite file, so closing the program does not wipe the memory.
"""

from __future__ import annotations

import uuid
from typing import Iterable

import chromadb


class AgentMemory:
    """A thin, opinionated wrapper around a ChromaDB collection."""

    def __init__(
        self,
        collection_name: str = "agent_memory",
        persist_path: str = "./chroma_db",
    ) -> None:
        # PersistentClient writes a SQLite file to disk. The directory
        # is created automatically if it does not yet exist.
        self.client = chromadb.PersistentClient(path=persist_path)

        # get_or_create_collection means the first run creates the
        # collection and later runs reuse the existing one. No manual
        # migration step needed.
        self.collection = self.client.get_or_create_collection(
            name=collection_name
        )

    # ------------------------------------------------------------------
    # Writing memories
    # ------------------------------------------------------------------

    def store(self, text: str, metadata: dict | None = None) -> str:
        """
        Write one fact into long-term memory.

        `text` is the thing you want the agent to remember. `metadata`
        is an optional dict of extra fields (like a timestamp or a
        conversation id) that ChromaDB will store alongside the vector.
        Returns the generated document id so the caller can delete or
        update it later if needed.
        """
        if not text or not text.strip():
            return ""  # silently ignore empty facts
        doc_id = str(uuid.uuid4())
        self.collection.add(
            documents=[text],
            ids=[doc_id],
            metadatas=[metadata or {"source": "conversation"}],
        )
        return doc_id

    def store_many(self, texts: Iterable[str]) -> list[str]:
        """Convenience: store several facts at once. Returns their ids."""
        return [self.store(t) for t in texts if t and t.strip()]

    # ------------------------------------------------------------------
    # Reading memories
    # ------------------------------------------------------------------

    def search(self, query: str, n_results: int = 3) -> list[str]:
        """
        Return up to `n_results` stored facts most relevant to `query`.

        If the collection is empty (for example, on first run) ChromaDB
        returns an empty list — there is no error. The caller can
        treat "no memories" as "no extra context."
        """
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_texts=[query],
            n_results=min(n_results, self.collection.count()),
        )
        # The query API always returns a list-of-lists because it
        # supports batched queries. We only ever ask about one query,
        # so we unwrap the outer list.
        documents = results.get("documents") or []
        return documents[0] if documents else []

    def get_context_for_prompt(self, user_message: str) -> str:
        """
        Return a pre-formatted 'briefing sheet' to append to the system
        prompt. If there are no relevant memories, returns an empty
        string so the caller can concatenate unconditionally.
        """
        memories = self.search(user_message)
        if not memories:
            return ""
        bullet_list = "\n".join(f"- {m}" for m in memories)
        return (
            "\n\nRelevant information from past conversations "
            "(use only if helpful):\n"
            f"{bullet_list}"
        )

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    def size(self) -> int:
        """How many memories are currently stored."""
        return self.collection.count()

    def wipe(self) -> None:
        """
        Delete every memory. Useful in tests or when the user asks
        the agent to 'forget everything'.
        """
        # ChromaDB does not have a single 'drop' call on a collection,
        # but we can delete by listing every id.
        all_ids = self.collection.get().get("ids", [])
        if all_ids:
            self.collection.delete(ids=all_ids)


# ----------------------------------------------------------------------
# Smoke test: run `python memory.py` to confirm ChromaDB works locally,
# completely independent of the LLM.
# ----------------------------------------------------------------------

if __name__ == "__main__":
    print("Phase 6 memory smoke test\n" + "-" * 30)
    mem = AgentMemory()
    print(f"Starting size: {mem.size()}")

    mem.store("The user's favourite city is Colombo.")
    mem.store("The user is studying at SLIIT in Sri Lanka.")
    mem.store("The user prefers concise answers.")
    print(f"After storing 3 facts: {mem.size()}")

    print("\nSearch: 'What does the user like?'")
    for m in mem.search("What does the user like?"):
        print(f"  * {m}")

    print("\nSearch: 'Where does the user study?'")
    for m in mem.search("Where does the user study?"):
        print(f"  * {m}")

    print("\nFormatted context block:")
    print(mem.get_context_for_prompt("Tell me about the user"))
