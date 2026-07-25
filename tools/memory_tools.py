"""Tools that let an agent read and write its own long-term knowledge base
(memory/knowledge_base.py) mid-run -- the agent decides what's worth
remembering, instead of a human curating notes by hand."""

from __future__ import annotations

from agent.harness import Tool
from memory.knowledge_base import KnowledgeBase


def make_memory_tools(kb: KnowledgeBase) -> tuple[Tool, Tool]:
    def save_note(text: str, tags: str = "") -> str:
        tag_tuple = tuple(t.strip() for t in tags.split(",") if t.strip())
        note = kb.add(text, tag_tuple)
        return f"Saved note #{note.id}."

    def search_notes(query: str) -> str:
        hits = kb.search(query)
        if not hits:
            return "No matching notes."
        return "\n".join(f"#{n.id} [{', '.join(n.tags)}] {n.text}" for n in hits)

    save_tool = Tool(
        name="save_note",
        description="Save a note to long-term memory, optionally comma-separated tagged.",
        func=save_note,
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "tags": {"type": "string"},
            },
            "required": ["text"],
        },
    )
    search_tool = Tool(
        name="search_notes",
        description="Search previously saved notes by keyword.",
        func=search_notes,
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )
    return save_tool, search_tool
