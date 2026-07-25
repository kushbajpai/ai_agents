"""
Toy embeddings: a deterministic hashing-trick bag-of-words vector, so RAG
runs with NO API key and NO model download. Swap `embed` for a real
embedding model (OpenAI text-embedding-3, Voyage, etc.) in production -- the
retriever code doesn't change, because it only depends on `embed` returning
a vector and `cosine_similarity` comparing two vectors. That seam is the
point: it's the same trick agent/fake_llm.py uses to keep the harness
swappable between a scripted model and a real one.

md5 (not the builtin `hash()`) because Python randomizes str hashing per
process by default -- this needs to be stable across runs to be testable.
"""

from __future__ import annotations
import hashlib
import math
import re

DIM = 256

# Stopwords are filtered because retrieval relevance is a threshold decision
# (rag/retriever.py's min_score): a query and an unrelated doc that only
# share function words ("the", "on", "and"...) would otherwise clear a
# similarity threshold on shared noise, not shared meaning -- masking the
# exact domain-gap failure mode RAG evaluation is supposed to catch.
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "with",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def _stable_bucket(token: str, dim: int) -> int:
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % dim


def embed(text: str, dim: int = DIM) -> list[float]:
    vec = [0.0] * dim
    for tok in _tokenize(text):
        vec[_stable_bucket(tok, dim)] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
