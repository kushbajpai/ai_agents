"""
Prompt formulas: small, reusable functions that assemble a prompt string
from parts, instead of hand-writing prose every time. Same idea as
agent/harness.py's "Job 1: prompt construction", factored out so these
formulas are reusable across the agent, the RAG pipeline, and eval judges.

Each formula documents WHEN to reach for it -- the failure mode it exists
to prevent, not just what it does.
"""

from __future__ import annotations


def role_task_format(role: str, task: str, output_format: str) -> str:
    """Use for: any single-turn generation where an unconstrained answer
    would come back in an unpredictable shape (prose when you wanted JSON,
    a paragraph when you wanted a bullet list)."""
    return (
        f"You are {role}.\n\n"
        f"Task: {task}\n\n"
        f"Respond in this format:\n{output_format}"
    )


def few_shot(instruction: str, examples: list[tuple[str, str]], query: str) -> str:
    """Use for: tasks where describing the desired behavior in words is
    harder than just showing 2-3 examples of correct input -> output."""
    demo = "\n\n".join(f"Input: {inp}\nOutput: {out}" for inp, out in examples)
    return f"{instruction}\n\n{demo}\n\nInput: {query}\nOutput:"


def chain_of_thought(task: str) -> str:
    """Use for: multi-step reasoning tasks where jumping straight to an
    answer skips steps a model would get right if forced to work through
    them. Ask for the reasoning in a separate block so it can be stripped
    before showing the user the final answer."""
    return (
        f"{task}\n\n"
        "Think through this step by step inside <thinking></thinking> tags, "
        "then give the final answer inside <answer></answer> tags."
    )


def rag_answer_prompt(question: str, context_chunks: list[str], cite: bool = True) -> str:
    """Use for: grounded question-answering over retrieved documents (RAG).
    Exists to fight the two RAG failure modes named in the challenges above:
    hallucination (model answers from parametric memory, ignoring context)
    and false confidence on out-of-scope questions (domain gap). Both are
    addressed by an explicit 'say you don't know' instruction plus citations."""
    context = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context_chunks))
    cite_instr = " Cite sources like [1] after each claim." if cite else ""
    return (
        "Answer the question using ONLY the context below. "
        "If the context doesn't contain the answer, say so explicitly instead "
        f"of guessing.{cite_instr}\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def critique_and_revise(draft: str, rubric: str) -> str:
    """Use for: raising the quality of a first-draft generation with a
    second pass, instead of accepting whatever the model produced on try 1.
    Cheap self-improvement loop; pairs well with evals/scorers.py's
    LLM-as-judge for measuring whether the revision actually helped."""
    return (
        f"Draft:\n{draft}\n\n"
        f"Rubric:\n{rubric}\n\n"
        "Critique the draft against the rubric, then rewrite it to fix every "
        "issue you found. Output only the revised version."
    )


def notes_to_post(notes: str, voice_examples: list[str], platform: str = "LinkedIn") -> str:
    """Use for: turning raw notes or a voice transcript into a platform-native
    post that sounds like the author instead of generic AI output (the
    'Content DNA' idea behind personal-branding tools) -- few-shot on the
    person's own past posts instead of an adjective-list style description,
    since real examples generalize voice better than describing it."""
    examples = "\n\n---\n\n".join(voice_examples)
    return (
        f"Write a {platform} post from these notes:\n{notes}\n\n"
        "Match the voice of these past posts by the same author (don't copy "
        f"them, just the tone and structure):\n\n{examples}\n\n"
        f"Output only the new {platform} post."
    )


def linkedin_profile_review_prompt(headline: str, summary: str, target_keywords: list[str]) -> str:
    """Use for: reviewing a LinkedIn profile for ATS/recruiter-search
    keyword coverage before publishing, instead of guessing which of your
    own keywords actually match what a recruiter's search filter looks for.
    Structured as an explicit per-keyword checklist rather than free-form
    feedback, so the coverage gaps are a list you can act on, not a
    paragraph you have to parse."""
    keywords = ", ".join(target_keywords)
    return (
        "You are an ATS-aware LinkedIn profile reviewer.\n\n"
        f"Headline: {headline}\n\nSummary: {summary}\n\n"
        f"Target keywords to check for coverage: {keywords}\n\n"
        "For each target keyword, say COVERED or MISSING with a one-line "
        "reason. Then give one concrete rewrite suggestion for the headline "
        "and one for the summary."
    )
