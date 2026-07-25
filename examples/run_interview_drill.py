"""
Simulate an interview-prep drill with gap analysis: given topics the
candidate wants to shore up, pick a weighted question set and grade a
sample answer against a keyword rubric.

Run from the repo root:  python -m examples.run_interview_drill
"""

from interview.drill import pick_drill, grade

WEAK_TOPICS = ["rag", "memory"]   # e.g. inferred from a past resume/interview gap

drill = pick_drill(WEAK_TOPICS, n=5)
print(f"Drill ({len(drill)} questions, weak topics first: {WEAK_TOPICS}):\n")
for q in drill:
    print(f"[{q.topic}/{q.difficulty}] {q.prompt}")

print("\n--- grading a sample answer ---")
sample_q = next(q for q in drill if q.id == "rag_1")
sample_answer = ("RAG has a retrieval half that fetches relevant chunks and a "
                  "generation half that writes the answer conditioned on them, "
                  "which cuts down on hallucination versus relying on parametric "
                  "knowledge alone.")
result = grade(sample_q, sample_answer)
print(f"Q: {sample_q.prompt}")
print(f"score: {result.score:.0%}  hit={result.hit}  missed={result.missed}")
