"""
ADVANCED: a full "notes -> voice-matched post -> self-revised post" content
pipeline, combining three earlier lessons -- memory/knowledge_base.py holds
the raw material (the "Postcast" idea: capture notes, don't lose them),
prompts.formulas.notes_to_post turns them into a draft in the author's own
voice (the "Content DNA" idea), and critique_and_revise cleans up the
result. Compare to run_career_tools_basic.py, which only does one
prompt-construction step with no pipeline behind it.

Run from the repo root:  python -m examples.run_career_tools_advanced
"""

from memory.knowledge_base import KnowledgeBase
from prompts.formulas import notes_to_post, critique_and_revise

VOICE_EXAMPLES = [
    "Shipped something today. Small win, but it matters.",
    "Six months ago this didn't work. Today it does.",
]
RUBRIC = "Include one concrete number. Cut generic hype words like 'amazing' or 'game-changing'."

# --- 1. capture raw material as notes, the way you would during the day ---
kb = KnowledgeBase()
kb.add("Added a relevance threshold to the RAG retriever today.", tags=("rag", "shipped"))
kb.add("Off-topic queries were pulling in irrelevant chunks just from shared "
       "stopwords -- filtering + a min_score cutoff fixed it, cut false "
       "retrievals from 3/3 to 0/3 on the test query.", tags=("rag", "shipped"))

raw_notes = "\n".join(n.text for n in kb.search("rag shipped"))
print("RAW NOTES:\n" + raw_notes)


def fake_draft_generate(prompt: str) -> str:
    # Stand-in for an LLM writing a first-pass post from the notes + voice
    # examples. Deliberately generic/hype-y, like an ungrounded first draft.
    return ("Amazing progress today! Made our RAG pipeline way more accurate "
             "with a game-changing fix. So excited about where this is going.")


def fake_revision_generate(prompt: str) -> str:
    # Stand-in for the same model revising against RUBRIC: swaps hype for
    # the concrete number that was already sitting in the notes.
    return ("Fixed a RAG retrieval bug today: off-topic queries were matching "
             "on shared stopwords alone. Added a relevance threshold -- false "
             "retrievals on the test query went from 3/3 to 0/3.")


draft_prompt = notes_to_post(raw_notes, VOICE_EXAMPLES)
draft = fake_draft_generate(draft_prompt)
print("\nDRAFT POST:\n" + draft)

revise_prompt = critique_and_revise(draft, RUBRIC)
revision = fake_revision_generate(revise_prompt)
print("\nREVISED POST:\n" + revision)

print(f"\nhas a concrete number: draft={any(c.isdigit() for c in draft)} "
      f"-> revision={any(c.isdigit() for c in revision)}")
