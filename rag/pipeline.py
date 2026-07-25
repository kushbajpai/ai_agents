"""
Three RAG shapes, built from the same pieces (rag/retriever.py +
prompts/formulas.py):

  NAIVE    query -> retrieve(top_k) -> stuff into prompt -> generate
  ADVANCED naive + query rewriting (broaden a vague query) + re-ranking
           (keyword-overlap re-score on top of the embedding pass)
  MODULAR  an explicit pipeline of swappable stages, so you can insert,
           remove, or reorder steps independently instead of editing one
           monolithic function

This mirrors the "naive / advanced / modular RAG" framing. `generate` is
injected (same pattern as agent/harness.py's llm_call) so the whole
pipeline is testable with a scripted fake model, no API key needed.
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Callable

from rag.retriever import Retriever, Chunk
from prompts.formulas import rag_answer_prompt


def words(text: str) -> set[str]:
    """Punctuation-insensitive tokenizer shared by rerank, is_grounded, and
    callers doing finer-grained faithfulness analysis -- a plain
    str.split() would treat 'jobs:' and 'jobs' as different tokens and
    undercount real overlap."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


Generate = Callable[[str], str]


@dataclass
class RAGResult:
    answer: str
    chunks: list[Chunk]
    prompt: str


# --- NAIVE -------------------------------------------------------------
def naive_rag(query: str, retriever: Retriever, generate: Generate, top_k: int = 3) -> RAGResult:
    chunks = retriever.retrieve(query, top_k=top_k)
    prompt = rag_answer_prompt(query, [c.text for c in chunks])
    return RAGResult(answer=generate(prompt), chunks=chunks, prompt=prompt)


# --- ADVANCED: query rewrite + re-rank ----------------------------------
def rewrite_query(query: str) -> str:
    """Toy rewrite: expand a short/vague query so retrieval has more to
    match on. A real system would call an LLM with a 'rewrite this search
    query' prompt instead of this length heuristic."""
    if len(query.split()) <= 3:
        return query + " explanation details context"
    return query


def rerank(query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
    """Toy re-ranker: keyword overlap on top of the embedding pass, a cheap
    proxy for a cross-encoder reranker in production."""
    terms = words(query)

    def score(c: Chunk) -> int:
        return len(terms & words(c.text))

    return sorted(chunks, key=score, reverse=True)[:top_k]


def advanced_rag(query: str, retriever: Retriever, generate: Generate,
                  fetch_k: int = 6, top_k: int = 3) -> RAGResult:
    expanded = rewrite_query(query)
    candidates = retriever.retrieve(expanded, top_k=fetch_k)
    chunks = rerank(query, candidates, top_k=top_k)
    prompt = rag_answer_prompt(query, [c.text for c in chunks])
    return RAGResult(answer=generate(prompt), chunks=chunks, prompt=prompt)


# --- MODULAR: an explicit, swappable stage pipeline ----------------------
Stage = Callable[[dict], dict]


def modular_rag(query: str, retriever: Retriever, generate: Generate,
                 stages: list[Stage] | None = None) -> RAGResult:
    """`stages` run in order over a shared dict state. The default pipeline
    reproduces `advanced_rag`, but callers can insert/remove/reorder stages
    (e.g. drop reranking, add a dedup stage) without touching this function
    -- that's the whole point of 'modular' RAG."""

    def stage_rewrite(state: dict) -> dict:
        state["query_expanded"] = rewrite_query(state["query"])
        return state

    def stage_retrieve(state: dict) -> dict:
        state["candidates"] = retriever.retrieve(state["query_expanded"], top_k=6)
        return state

    def stage_rerank(state: dict) -> dict:
        state["chunks"] = rerank(state["query"], state["candidates"], top_k=3)
        return state

    def stage_generate(state: dict) -> dict:
        state["prompt"] = rag_answer_prompt(state["query"], [c.text for c in state["chunks"]])
        state["answer"] = generate(state["prompt"])
        return state

    stages = stages or [stage_rewrite, stage_retrieve, stage_rerank, stage_generate]
    state = {"query": query}
    for stage in stages:
        state = stage(state)
    return RAGResult(answer=state["answer"], chunks=state["chunks"], prompt=state["prompt"])


# --- FAILURE MODE: is the answer actually grounded in what was retrieved? -
def is_grounded(answer: str, chunks: list[Chunk]) -> bool:
    """Cheap faithfulness check: does the answer share vocabulary with the
    retrieved chunks, or did the model likely answer from parametric memory
    instead of the provided context? Real systems use an LLM judge (see
    evals/scorers.py's mock_judge for the same pattern) or an NLI model.
    Fails closed: no chunks retrieved means never grounded, on purpose --
    that's the domain-gap failure mode, and it should be visible, not hidden
    behind a confident-sounding answer."""
    if not chunks:
        return False
    answer_terms = words(answer)
    context_terms = words(" ".join(c.text for c in chunks))
    overlap = answer_terms & context_terms
    return len(overlap) >= 3
