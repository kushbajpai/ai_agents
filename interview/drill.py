"""
Interview drilling with gap analysis: given the topics a candidate is weak
in (self-reported, or inferred from past wrong answers), prioritize
questions from those topics first -- the same idea as the reel's
"gap analysis" interview-prep tools, built from this repo's own question
bank instead of a third-party service.

Grading reuses evals/scorers.py's pattern: a deterministic keyword-rubric
mock judge stands in for an LLM grader, so drills run and test with no API.
"""

from __future__ import annotations
from dataclasses import dataclass

from interview.question_bank import BANK, Question


@dataclass
class DrillResult:
    question: Question
    answer: str
    score: float           # 0.0 - 1.0, fraction of rubric keywords hit
    hit: tuple[str, ...]
    missed: tuple[str, ...]


def pick_drill(weak_topics: list[str], n: int = 5) -> list[Question]:
    """Weak topics first (in the order given), then everything else, so a
    fixed-length drill spends its budget where the gaps are."""
    weak = [q for t in weak_topics for q in BANK if q.topic == t]
    rest = [q for q in BANK if q.topic not in weak_topics]
    ordered = weak + rest
    seen: set[str] = set()
    picked: list[Question] = []
    for q in ordered:
        if q.id not in seen:
            picked.append(q)
            seen.add(q.id)
        if len(picked) == n:
            break
    return picked


def grade(question: Question, answer: str) -> DrillResult:
    lower = answer.lower()
    hit = tuple(kw for kw in question.rubric_keywords if kw in lower)
    missed = tuple(kw for kw in question.rubric_keywords if kw not in lower)
    score = len(hit) / len(question.rubric_keywords) if question.rubric_keywords else 0.0
    return DrillResult(question, answer, score, hit, missed)
