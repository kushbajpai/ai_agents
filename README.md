# ai_agents — building agents from scratch to advanced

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

Lessons 5-7 (memory, RAG, interview drills) are also dependency-free. Each
one has a **basic** example (the minimum working version) and an
**advanced** one (what basic is missing) — run them in that order:

```bash
# Prompt engineering
python -m examples.run_prompt_formulas          # basic:    every formula in isolation, no generation step
python -m examples.run_prompt_formula_pipeline  # advanced: RAG + critique-and-revise, a coarse vs fine faithfulness check

# RAG (Lesson 6)
python -m examples.run_rag_basic                # basic:    one doc, one query, naive_rag only
python -m examples.run_rag_agent                # advanced: naive/advanced/modular pipelines, a RAG agent, a failure mode

# Memory & context management (Lesson 5)
python -m examples.run_knowledge_agent           # basic:    agent saves/searches notes mid-run, single session
python -m examples.run_memory_persistence         # advanced: notes survive across sessions (save/load) + long-transcript summarization

# Interview drills (Lesson 7)
python -m examples.run_interview_drill           # basic:    fixed-length gap-analysis drill
python -m examples.run_interview_adaptive         # advanced: difficulty adapts to each answer (a mini staircase CAT)

# Career tools (prompt formulas applied to the reel's LinkedIn/branding topics)
python -m examples.run_career_tools_basic         # basic:    ATS keyword-coverage profile review
python -m examples.run_career_tools_advanced      # advanced: notes -> voice-matched post -> self-revised post

python -m evals.test_prompts             # prompt formula tests, incl. the LinkedIn review formula
python -m evals.test_memory              # knowledge base (incl. persistence) + context manager tests
python -m evals.test_rag                 # embeddings, retriever, RAG pipeline tests
python -m evals.test_interview           # question bank + drill grading + adaptive difficulty tests
```

## Layout

| Path | What it teaches |
|------|-----------------|
| `agent/harness.py`  | **The harness** — the 6-job loop that turns an LLM into an agent |
| `agent/fake_llm.py` | A scripted, deterministic model so the agent runs/tests with no API |
| `tools/basic_tools.py` | Tools = function + schema; includes a *safe* calculator (no `eval`) |
| `frameworks/` | The same agent rebuilt on LangGraph and smolagents, mapped back to `harness.py`'s 6 jobs |
| `prompts/formulas.py` | Reusable prompt formulas (role/task, few-shot, chain-of-thought, grounded RAG QA, critique-and-revise, notes-to-post, LinkedIn review) — each documents the failure mode it prevents |
| `memory/` | Lesson 5: a Karpathy-style note store with disk persistence (`knowledge_base.py`) + context-window summarization (`context_manager.py`) |
| `rag/` | Lesson 6: dependency-free embeddings, chunking + relevance-thresholded retrieval, and naive/advanced/modular RAG pipelines with a faithfulness check |
| `interview/` | Lesson 7: a question bank on this repo's own lessons + a fixed gap-analysis picker and an adaptive difficulty staircase, with a rubric grader |
| `examples/` | Runnable end-to-end agents |
| `evals/` | Tests + agent/RAG/prompt evaluation |

## The 6 jobs of a harness (see `harness.py`)
1. Prompt construction  2. The loop  3. Parsing
4. Tool execution  5. Context management  6. Control (stop conditions)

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
