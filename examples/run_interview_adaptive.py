"""
ADVANCED: an adaptive drill, versus run_interview_drill.py's (basic) fixed
gap-analysis list. Each answer's grade decides the NEXT question's
difficulty -- get one right, it gets harder; get one wrong, it backs off.
Same idea the reel's mock-interview tools use ("probe weak spots"), built
as a minimal staircase (interview/drill.py's next_difficulty +
next_question) instead of full item-response-theory adaptive testing.

Run from the repo root:  python -m examples.run_interview_adaptive
"""

from interview.drill import grade, next_difficulty, next_question

TOPIC = "rag"

# Scripted answers standing in for a real candidate typing responses --
# deliberately alternating strong/weak so the staircase visibly moves both
# directions instead of climbing (or dropping) in one line.
SCRIPTED_ANSWERS = {
    "rag_1": "RAG has a retrieval half and a generation half, which reduces hallucination.",
    "rag_2": "not sure, something about splitting documents?",
    "rag_3": "You can check faithfulness by measuring word overlap between the "
              "answer and the retrieved context, or use an LLM judge.",
}

difficulty = "easy"
asked: set[str] = set()

print(f"Adaptive drill on topic={TOPIC!r}, starting at difficulty={difficulty!r}\n")

for round_num in range(1, 4):
    question = next_question(TOPIC, difficulty, asked)
    if question is None:
        print("no more unseen questions on this topic -- drill ends early")
        break
    asked.add(question.id)

    answer = SCRIPTED_ANSWERS.get(question.id, "")
    result = grade(question, answer)
    correct = result.score >= 0.5

    print(f"round {round_num} [{question.difficulty}] {question.prompt}")
    print(f"  answer: {answer!r}")
    print(f"  score: {result.score:.0%}  {'CORRECT' if correct else 'INCORRECT'} "
          f"(missed: {result.missed})")

    difficulty = next_difficulty(question.difficulty, correct)
    print(f"  -> next difficulty: {difficulty!r}\n")
