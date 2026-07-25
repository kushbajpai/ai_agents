"""
Chunking + retrieval: the "R" in RAG. Split documents into overlapping
chunks (so an answer sitting near a chunk boundary isn't lost), embed each
chunk once at index time, then rank by cosine similarity to the query
embedding at query time.
"""

from __future__ import annotations
from dataclasses import dataclass

from rag.embeddings import embed, cosine_similarity


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    vector: list[float]


def chunk_text(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    if size <= overlap:
        raise ValueError("size must be greater than overlap")
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


class Retriever:
    def __init__(self):
        self._chunks: list[Chunk] = []
        self._next_id = 1

    def index(self, text: str, source: str, size: int = 200, overlap: int = 40) -> int:
        pieces = chunk_text(text, size=size, overlap=overlap)
        for piece in pieces:
            self._chunks.append(Chunk(self._next_id, piece, source, embed(piece)))
            self._next_id += 1
        return len(pieces)

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.15) -> list[Chunk]:
        # min_score matters more than it looks: without it, a corpus smaller
        # than top_k returns EVERY chunk for ANY query (shared stopwords
        # alone give a nonzero score), which hides the domain-gap failure
        # mode instead of surfacing it. See rag/pipeline.py's is_grounded.
        q = embed(query)
        scored = [(cosine_similarity(q, c.vector), c) for c in self._chunks]
        scored.sort(key=lambda pair: -pair[0])
        return [c for score, c in scored[:top_k] if score >= min_score]

    def __len__(self) -> int:
        return len(self._chunks)
