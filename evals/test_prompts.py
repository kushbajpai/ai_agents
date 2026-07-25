"""Tests for prompts/formulas.py -- checking structure, not prompt quality
(you can't unit-test "is this a good prompt", but you CAN test that each
formula includes the sections/placeholders it promises).

Run:  python -m evals.test_prompts
"""

from prompts.formulas import (
    role_task_format, few_shot, chain_of_thought, rag_answer_prompt,
    critique_and_revise, notes_to_post, linkedin_profile_review_prompt,
)


def test_role_task_format_includes_all_parts():
    p = role_task_format("a math tutor", "explain fractions", "one paragraph")
    assert "math tutor" in p and "explain fractions" in p and "one paragraph" in p


def test_few_shot_orders_examples_before_query():
    p = few_shot("classify sentiment", [("great!", "positive"), ("bad", "negative")], "ok i guess")
    assert p.index("great!") < p.index("ok i guess")


def test_chain_of_thought_has_thinking_and_answer_tags():
    p = chain_of_thought("what is 9*9?")
    assert "<thinking>" in p and "<answer>" in p


def test_rag_answer_prompt_instructs_not_to_guess():
    p = rag_answer_prompt("what year?", ["doc says nothing about years"])
    assert "guessing" in p.lower()


def test_rag_answer_prompt_cites_sources_when_enabled():
    p = rag_answer_prompt("q", ["chunk a", "chunk b"], cite=True)
    assert "[1]" in p and "Cite" in p


def test_rag_answer_prompt_omits_citation_instruction_when_disabled():
    p = rag_answer_prompt("q", ["chunk a"], cite=False)
    assert "Cite sources" not in p


def test_critique_and_revise_includes_draft_and_rubric():
    p = critique_and_revise("my draft", "must be under 100 words")
    assert "my draft" in p and "under 100 words" in p


def test_notes_to_post_includes_voice_examples():
    p = notes_to_post("shipped a new feature", ["past post one", "past post two"])
    assert "past post one" in p and "past post two" in p


def test_linkedin_profile_review_prompt_lists_every_keyword():
    p = linkedin_profile_review_prompt("Engineer", "I write code.", ["Python", "RAG"])
    assert "Python" in p and "RAG" in p and "COVERED or MISSING" in p


def test_linkedin_profile_review_prompt_includes_headline_and_summary():
    p = linkedin_profile_review_prompt("My Headline", "My Summary", ["x"])
    assert "My Headline" in p and "My Summary" in p


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all prompt formula tests passed")
