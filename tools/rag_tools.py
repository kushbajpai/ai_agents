"""A `retrieve` Tool that plugs the RAG retriever into the agent harness --
turns retrieval from a standalone pipeline step (rag/pipeline.py) into
something an Agent can call mid-reasoning: a multi-step RAG agent."""

from __future__ import annotations

from agent.harness import Tool
from rag.retriever import Retriever


def make_retrieve_tool(retriever: Retriever) -> Tool:
    def retrieve(query: str, top_k: int = 3) -> str:
        chunks = retriever.retrieve(query, top_k=top_k)
        if not chunks:
            return "No relevant documents found."
        return "\n".join(f"[{c.id}] ({c.source}) {c.text}" for c in chunks)

    return Tool(
        name="retrieve",
        description="Search the indexed documents and return the most relevant passages.",
        func=retrieve,
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 3},
            },
            "required": ["query"],
        },
    )
