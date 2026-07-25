"""
Demonstrates naive vs advanced vs modular RAG (rag/pipeline.py), the
grounding/faithfulness check, a retrieval failure mode, and a RAG AGENT
where the model decides when to call `retrieve` mid-reasoning instead of
retrieval running unconditionally up front.

Run from the repo root:  python -m examples.run_rag_agent
"""

from agent.harness import Agent
from agent.fake_llm import make_scripted_llm
from rag.retriever import Retriever
from rag.pipeline import naive_rag, advanced_rag, modular_rag, is_grounded
from tools.rag_tools import make_retrieve_tool

DOCS = [
    ("A harness has 6 jobs: prompt construction, the loop, parsing, tool "
     "execution, context management, and control. It is the scaffolding "
     "that turns a text-predicting model into an agent.", "harness.py"),
    ("RAG combines retrieval with generation: fetch relevant chunks from a "
     "corpus, then condition the model's answer on them, instead of relying "
     "on the model's frozen parametric memory. This reduces hallucination "
     "on knowledge-intensive questions.", "rag_notes.md"),
    ("Evals score an agent on outcome, trajectory, efficiency, and an "
     "LLM-as-judge for open-ended answers. Outcome alone misses a correct "
     "answer reached the wasteful way.", "evals_notes.md"),
]

retriever = Retriever()
for text, source in DOCS:
    retriever.index(text, source)


def fake_generate(prompt: str) -> str:
    # Stand-in for an LLM call: this only proves the RAG prompt was built
    # correctly (see prompts/formulas.rag_answer_prompt) -- it doesn't
    # "reason" about the context the way a real model would.
    if "harness" in prompt.lower():
        return "A harness has 6 jobs: prompt, loop, parsing, tool execution, context, control. [1]"
    return "I don't know based on the given context."


print("--- naive vs advanced RAG ---")
for name, fn in [("naive", naive_rag), ("advanced", advanced_rag)]:
    result = fn("what are the jobs of a harness", retriever, fake_generate)
    print(f"[{name}] answer: {result.answer!r}  grounded={is_grounded(result.answer, result.chunks)}")

modular_result = modular_rag("harness jobs", retriever, fake_generate)
print(f"[modular] answer: {modular_result.answer!r}")

print("\n--- failure mode: query with nothing relevant indexed ---")
off_topic = naive_rag("what's the weather tomorrow", retriever, fake_generate)
sources = [c.source for c in off_topic.chunks]
print(f"chunks retrieved: {sources or 'none'}")
print(f"answer: {off_topic.answer!r}")
print(f"grounded={is_grounded(off_topic.answer, off_topic.chunks)} "
      "(the relevance threshold let a weak match through, but the answer "
      "correctly declines instead of hallucinating -- and grounding still "
      "catches that it isn't backed by the retrieved text)")

print("\n--- a RAG AGENT: the model decides when to retrieve ---")
SYSTEM = "You are a research agent. Use `retrieve` to find facts before answering."
script = [
    {"type": "tool_use", "tool": "retrieve", "args": {"query": "harness jobs"},
     "thought": "Look up the relevant passage first."},
    {"type": "final", "text": "A harness has 6 jobs: prompt, loop, parsing, "
                               "tool execution, context, control. [source: harness.py]"},
]
agent = Agent(llm_call=make_scripted_llm(script), tools=[make_retrieve_tool(retriever)],
              system_prompt=SYSTEM, max_steps=10)
agent_result = agent.run("What are the jobs of an agent harness?")
print(f"final: {agent_result.output}")
for i, s in enumerate(agent_result.steps, 1):
    if s.tool:
        print(f"  {i}. {s.tool}({s.args}) -> {s.observation[:80]}...")
