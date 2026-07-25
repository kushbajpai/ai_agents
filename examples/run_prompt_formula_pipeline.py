"""
ADVANCED: chain prompt formulas into a two-pass self-improvement loop,
applied to RAG grounding specifically -- generate a first-pass RAG answer,
critique it against a "every claim must be supported" rubric, regenerate a
revision, and measure whether the revision is actually MORE grounded than
the draft. This is where prompts/formulas.py and rag/pipeline.py meet.
Compare to run_prompt_formulas.py, which shows formulas in isolation with
no generation step at all.

Also demonstrates a real limitation worth knowing: is_grounded() is a
coarse boolean (does the answer share >=3 words with the context at all?).
It can stay True even when one clause is a fabricated add-on, because the
REST of the answer is grounded. A finer per-word "unsupported terms" check
(built here from rag.pipeline.words(), the same tokenizer is_grounded uses)
catches what the boolean misses -- which is exactly why production systems
use claim-level NLI models or an LLM judge instead of a single yes/no flag.

Run from the repo root:  python -m examples.run_prompt_formula_pipeline
"""

from rag.retriever import Retriever
from rag.pipeline import naive_rag, is_grounded, words
from prompts.formulas import critique_and_revise

RUBRIC = ("Every claim must be directly supported by the retrieved context. "
          "Remove or flag any claim the context doesn't back up.")

retriever = Retriever()
retriever.index(
    "A harness has 6 jobs: prompt construction, the loop, parsing, tool "
    "execution, context management, and control.",
    "harness.py",
)


def fake_draft_generate(prompt: str) -> str:
    # A weak first-pass model: gets the retrieved facts right, but ALSO
    # tacks on an unsupported claim -- a realistic hallucination failure
    # mode even when relevant context WAS retrieved.
    return ("A harness has 6 jobs: prompt, loop, parsing, tool execution, "
            "context, control. It's used by every major AI lab.")


def fake_revision_generate(prompt: str) -> str:
    # Stand-in for the same model asked to critique+revise against the
    # rubric above: it drops the claim the context never supported.
    return "A harness has 6 jobs: prompt, loop, parsing, tool execution, context, control."


draft = naive_rag("what are the harness jobs", retriever, fake_draft_generate)
context_text = " ".join(c.text for c in draft.chunks)
draft_unsupported = sorted(words(draft.answer) - words(context_text))

print("DRAFT:", draft.answer)
print("is_grounded (coarse):", is_grounded(draft.answer, draft.chunks))
print("unsupported terms (fine-grained):", draft_unsupported)

revise_prompt = critique_and_revise(draft.answer, RUBRIC)
revision = fake_revision_generate(revise_prompt)
revision_unsupported = sorted(words(revision) - words(context_text))

print("\nREVISION:", revision)
print("is_grounded (coarse):", is_grounded(revision, draft.chunks))
print("unsupported terms (fine-grained):", revision_unsupported)

print(f"\nunsupported term count: {len(draft_unsupported)} -> {len(revision_unsupported)}")
print("(is_grounded stayed True the whole time -- the fine-grained check is "
      "what actually shows the critique-and-revise pass did something.)")
