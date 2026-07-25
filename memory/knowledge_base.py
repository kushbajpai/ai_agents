"""
A personal knowledge system, in the spirit of Andrej Karpathy's "append-only
log + retrieval" workflow: capture notes as you learn, then find them again
by tag or keyword instead of trying to remember everything or re-deriving it.

This is deliberately NOT a vector database. rag/ builds real (if toy)
embeddings for semantic search over documents; this module is the older,
cheaper alternative -- exact tag/keyword indexing -- which is often good
enough for a personal note store and needs no embedding call at all.
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass
class Note:
    id: int
    text: str
    tags: tuple[str, ...]
    created_at: str


class KnowledgeBase:
    """Append-only note store with tag and keyword search."""

    def __init__(self):
        self._notes: list[Note] = []
        self._next_id = 1

    def add(self, text: str, tags: tuple[str, ...] = ()) -> Note:
        note = Note(
            id=self._next_id,
            text=text,
            tags=tuple(t.lower() for t in tags),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._notes.append(note)
        self._next_id += 1
        return note

    def by_tag(self, tag: str) -> list[Note]:
        tag = tag.lower()
        return [n for n in self._notes if tag in n.tags]

    def search(self, query: str, top_k: int = 5) -> list[Note]:
        """Keyword-overlap ranking: no embeddings, no dependency, exact
        terms only. Good enough for a personal note store; see rag/ for
        semantic search over larger, less curated document collections."""
        terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = []
        for note in self._notes:
            note_terms = set(re.findall(r"[a-z0-9]+", note.text.lower()))
            overlap = len(terms & note_terms) + len(terms & set(note.tags))
            if overlap:
                scored.append((overlap, note))
        scored.sort(key=lambda pair: (-pair[0], pair[1].id))
        return [n for _, n in scored[:top_k]]

    def __len__(self) -> int:
        return len(self._notes)
