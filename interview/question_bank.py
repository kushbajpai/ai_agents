"""
A question bank for agent/RAG/ML-systems interview drills. The questions
are about this repo's own lessons, so drilling them doubles as review.
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Question:
    id: str
    topic: str          # matches a lesson: harness, evals, rag, memory, tools, frameworks
    difficulty: str      # "easy" | "medium" | "hard"
    prompt: str
    rubric_keywords: tuple[str, ...]   # substrings a good answer should mention


BANK: list[Question] = [
    Question("harness_1", "harness", "easy",
             "What are the 6 jobs of an agent harness?",
             ("prompt", "loop", "pars", "tool", "context", "control")),
    Question("harness_2", "harness", "medium",
             "Why is native tool-calling preferred over hand-parsing JSON from free text?",
             ("provider", "reliab", "parsing", "structured")),
    Question("harness_3", "harness", "hard",
             "Why should the LLM call be dependency-injected into the harness instead of hardcoded?",
             ("test", "swap", "fake", "isolat")),
    Question("evals_1", "evals", "easy",
             "Name the four ways to score an agent run.",
             ("outcome", "trajectory", "efficiency", "judge")),
    Question("evals_2", "evals", "medium",
             "Give an example where outcome scoring passes but trajectory scoring should fail.",
             ("correct", "wasteful", "extra", "path")),
    Question("rag_1", "rag", "easy",
             "What are the two halves of RAG and what does each one solve?",
             ("retriev", "generat", "hallucinat", "knowledge")),
    Question("rag_2", "rag", "medium",
             "Why chunk documents with overlap instead of splitting them into disjoint blocks?",
             ("boundary", "context", "lost", "overlap")),
    Question("rag_3", "rag", "hard",
             "How would you detect that a RAG answer is not grounded in the retrieved context?",
             ("faithful", "overlap", "judge", "hallucinat")),
    Question("memory_1", "memory", "medium",
             "How do you manage an agent's context window as a conversation grows past its limit?",
             ("summar", "recent", "trim", "window")),
    Question("tools_1", "tools", "easy",
             "Why is calling eval() on model output a security risk, and what's the fix?",
             ("eval", "remote", "code", "whitelist", "ast")),
    Question("frameworks_1", "frameworks", "medium",
             "What do LangGraph and smolagents give you that this repo's harness.py doesn't?",
             ("state", "graph", "batter", "ecosystem", "built")),
]


def by_topic(topic: str) -> list[Question]:
    return [q for q in BANK if q.topic == topic]


def topics() -> list[str]:
    seen: list[str] = []
    for q in BANK:
        if q.topic not in seen:
            seen.append(q.topic)
    return seen
