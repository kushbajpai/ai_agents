"""Tests for interview/question_bank.py and interview/drill.py.

Run:  python -m evals.test_interview
"""

from interview.question_bank import BANK, by_topic
from interview.drill import pick_drill, grade


def test_question_bank_ids_are_unique():
    ids = [q.id for q in BANK]
    assert len(ids) == len(set(ids))


def test_by_topic_filters_correctly():
    rag_qs = by_topic("rag")
    assert rag_qs and all(q.topic == "rag" for q in rag_qs)


def test_pick_drill_prioritizes_weak_topics_first():
    drill = pick_drill(["rag"], n=3)
    assert drill[0].topic == "rag"


def test_pick_drill_respects_requested_length():
    drill = pick_drill(["memory"], n=4)
    assert len(drill) == 4


def test_pick_drill_has_no_duplicate_questions():
    drill = pick_drill([], n=len(BANK))
    ids = [q.id for q in drill]
    assert len(ids) == len(set(ids))


def test_grade_scores_full_credit_for_all_keywords_present():
    q = by_topic("evals")[0]  # evals_1: outcome, trajectory, efficiency, judge
    answer = "You score outcome, trajectory, efficiency, and use an llm judge."
    result = grade(q, answer)
    assert result.score == 1.0
    assert result.missed == ()


def test_grade_scores_partial_credit():
    q = by_topic("evals")[0]
    result = grade(q, "you check outcome only")
    assert 0.0 < result.score < 1.0


def test_grade_scores_zero_for_empty_answer():
    q = by_topic("evals")[0]
    result = grade(q, "")
    assert result.score == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all interview drill tests passed")
