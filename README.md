# ai_agents — building agents from scratch to advanced

![tests](https://github.com/kushbajpai/ai_agents/actions/workflows/tests.yml/badge.svg) ![Python](https://img.shields.io/badge/Python-3.12-blue) ![No API key needed](https://img.shields.io/badge/API%20key-not%20needed-brightgreen) ![License: MIT](https://img.shields.io/badge/License-MIT-blue)

A learning repo that mirrors a from-scratch → advanced agents curriculum.
Every abstraction here is deliberately hand-built so you understand what
LangGraph / smolagents / CrewAI do under the hood.

## Run it (no API key needed)

```bash
python -m examples.run_math_agent     # watch an agent solve a multi-step task
python -m evals.test_harness          # test the harness deterministically
python -m evals.run_eval              # score the agent: outcome + trajectory + judge
```

The framework rebuilds below need `pip install -r requirements-frameworks.txt` first (the rest of the repo stays dependency-free):

```bash
python -m examples.run_langgraph_agent   # same task, rebuilt on LangGraph
python -m examples.run_smolagents_agent  # same task, rebuilt on smolagents
python -m evals.test_frameworks          # same behavioral tests, both frameworks
```

Lessons 5-7 (memory, RAG, interview drills) are also dependency-free:

```bash
python -m examples.run_knowledge_agent   # agent with long-term memory (save_note / search_notes)
python -m examples.run_rag_agent         # naive vs advanced vs modular RAG, a RAG agent, a failure mode
python -m examples.run_interview_drill   # gap-analysis drill over this repo's own lessons

python -m evals.test_prompts             # prompt formula structure tests
python -m evals.test_memory              # knowledge base + context manager tests
python -m evals.test_rag                 # embeddings, retriever, RAG pipeline tests
python -m evals.test_interview           # question bank + drill grading tests
```

## Layout

| Path | What it teaches |
|------|-----------------|
| `agent/harness.py`  | **The harness** — the 6-job loop that turns an LLM into an agent |
| `agent/fake_llm.py` | A scripted, deterministic model so the agent runs/tests with no API |
| `tools/basic_tools.py` | Tools = function + schema; includes a *safe* calculator (no `eval`) |
| `frameworks/` | The same agent rebuilt on LangGraph and smolagents, mapped back to `harness.py`'s 6 jobs |
| `prompts/formulas.py` | Reusable prompt formulas (role/task, few-shot, chain-of-thought, grounded RAG QA, critique-and-revise) — each documents the failure mode it prevents |
| `memory/` | Lesson 5: a Karpathy-style note store (`knowledge_base.py`) + context-window summarization (`context_manager.py`) |
| `rag/` | Lesson 6: dependency-free embeddings, chunking + retrieval, and naive/advanced/modular RAG pipelines with a faithfulness check |
| `interview/` | Lesson 7: a question bank on this repo's own lessons + gap-analysis drill picker and rubric grader |
| `examples/` | Runnable end-to-end agents |
| `evals/` | Tests + agent/RAG/prompt evaluation |

## The 6 jobs of a harness (see `harness.py`)
1. Prompt construction  2. The loop  3. Parsing
4. Tool execution  5. Context management  6. Control (stop conditions)

```mermaid
flowchart LR
  T[Task] --> P["1 · Build prompt<br/>system + tools + history"]
  P --> M["2 · Call model<br/>(bounded by max_steps)"]
  M --> X["3 · Parse action"]
  X -- final --> A[Answer]
  X -- tool_use --> E["4 · Run tool"]
  E --> C["5 · Append observation<br/>to history"]
  C --> M
  M -. "6 · max_steps reached" .-> S[Stop]
```

## Syllabus / roadmap
- [x] Lesson 1 — What an agent is (Think → Act → Observe)
- [x] Lesson 2 — The harness (this repo's core)
- [x] Lesson 3 — Agent evals (`evals/`: outcome vs trajectory, efficiency, LLM-as-judge)
- [x] Lesson 4 — Frameworks: LangGraph & smolagents (map back to `harness.py`)
- [x] Lesson 5 — Memory & context management at scale (`memory/`)
- [x] Lesson 6 — RAG agents, failure modes (`rag/`, `tools/rag_tools.py`)
- [x] Lesson 7 — Interview drills (`interview/`)
- [ ] Lesson 8 — Multi-agent systems

## Key principles baked into the code
- **Native tool-calling > hand-parsing JSON** — move parsing to the provider.
- **Inject the model** — makes the harness testable in isolation.
- **Always bound the loop** — `max_steps` prevents infinite/expensive runs.
- **Feed errors back to the model** — let it recover instead of crashing.
- **Trace everything** — you cannot evaluate what you cannot observe.

## License

[MIT](LICENSE)

---

Built by [Kushagra Bajpai](https://kushagrabajpai.lovable.app/) · [GitHub](https://github.com/kushbajpai) · [LinkedIn](https://www.linkedin.com/in/kushbajpai/)
