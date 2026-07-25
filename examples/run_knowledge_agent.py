"""
An agent with long-term memory: it can save notes and search them mid-run,
via memory/knowledge_base.py + tools/memory_tools.py. Karpathy-style
"append-only log + retrieval" instead of trying to hold everything in the
prompt.

Run from the repo root:  python -m examples.run_knowledge_agent
"""

from agent.harness import Agent
from agent.fake_llm import make_scripted_llm
from memory.knowledge_base import KnowledgeBase
from tools.memory_tools import make_memory_tools

SYSTEM = ("You are a research agent. Check memory before answering, "
          "and save useful facts as you learn them.")

kb = KnowledgeBase()
save_note, search_notes = make_memory_tools(kb)

script = [
    {"type": "tool_use", "tool": "search_notes", "args": {"query": "harness jobs"},
     "thought": "Check if I've already learned this."},
    {"type": "tool_use", "tool": "save_note",
     "args": {"text": "A harness has 6 jobs: prompt, loop, parse, tool exec, context, control.",
              "tags": "agents, harness"},
     "thought": "Nothing found -- save the fact for next time."},
    {"type": "final", "text": "A harness has 6 jobs: prompt construction, the loop, parsing, "
                               "tool execution, context management, and control."},
]

agent = Agent(llm_call=make_scripted_llm(script), tools=[save_note, search_notes],
              system_prompt=SYSTEM, max_steps=10)

result = agent.run("What are the 6 jobs of an agent harness? Remember it for later.")

print("FINAL:", result.output)
print("\n--- TRACE ---")
for i, s in enumerate(result.steps, 1):
    if s.tool:
        print(f"{i}. {s.tool}({s.args}) -> {s.observation}")

print(f"\nKnowledge base now has {len(kb)} note(s).")

# Prove the note is actually retrievable later, from a fresh search.
print("search('harness'):", [n.text for n in kb.search("harness")])
