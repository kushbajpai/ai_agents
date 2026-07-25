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
import json
import re
from dataclasses import asdict, dataclass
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

    # -- persistence: notes are only useful long-term if they outlive the
    # process. This is the difference between a "personal knowledge system"
    # and a scratch buffer that resets every run. --------------------------
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump([asdict(n) for n in self._notes], f, indent=2)

    @classmethod
    def load(cls, path: str) -> "KnowledgeBase":
        kb = cls()
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        for row in rows:
            kb._notes.append(Note(id=row["id"], text=row["text"],
                                   tags=tuple(row["tags"]), created_at=row["created_at"]))
        kb._next_id = max((n.id for n in kb._notes), default=0) + 1
        return kb
