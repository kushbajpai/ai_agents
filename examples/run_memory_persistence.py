"""
ADVANCED: two things run_knowledge_agent.py (basic) doesn't cover --

  1. Persistence across sessions: notes saved with .save() in a "session 1"
     process should still be there when a fresh KnowledgeBase.load()s them
     in "session 2". An in-memory-only note store is a scratch buffer, not
     a knowledge system.
  2. Context management on a LONG transcript: once an agent's step history
     grows past ContextManager.keep_recent, older steps collapse into one
     summary line instead of staying verbatim in every future prompt.

Run from the repo root:  python -m examples.run_memory_persistence
"""

import os
import tempfile

from agent.harness import Step
from memory.knowledge_base import KnowledgeBase
from memory.context_manager import ContextManager

# --- 1. persistence across two sessions ------------------------------
print("=== session 1: save notes, persist to disk ===")
session_1_kb = KnowledgeBase()
session_1_kb.add("A harness has 6 jobs.", tags=("agents", "harness"))
session_1_kb.add("RAG reduces hallucination by grounding answers in retrieved text.",
                  tags=("rag",))

path = os.path.join(tempfile.gettempdir(), "ai_agents_kb_demo.json")
session_1_kb.save(path)
print(f"saved {len(session_1_kb)} notes to {path}")

print("\n=== session 2: fresh process, load from disk ===")
session_2_kb = KnowledgeBase.load(path)
print(f"loaded {len(session_2_kb)} notes")
for note in session_2_kb.search("rag"):
    print(f"  #{note.id} [{', '.join(note.tags)}] {note.text}")

os.remove(path)  # clean up the demo file

# --- 2. context management on a long transcript ------------------------
print("\n=== a 12-step transcript, windowed down to the last 4 ===")
long_history = [
    Step(thought=None, tool="calculator", args={"expression": str(i)}, observation=str(i))
    for i in range(12)
]
cm = ContextManager(keep_recent=4)
summary, recent = cm.window(long_history)

print("summary of older steps:", summary)
print(f"steps kept verbatim: {len(recent)} (out of {len(long_history)} total)")
print("-> a real agent would put `summary` + `recent` in the next prompt "
      "instead of all 12 steps, keeping the prompt bounded as the run grows.")
