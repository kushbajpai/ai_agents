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

## Layout

| Path | What it teaches |
|------|-----------------|
| `agent/harness.py`  | **The harness** — the 6-job loop that turns an LLM into an agent |
| `agent/fake_llm.py` | A scripted, deterministic model so the agent runs/tests with no API |
| `tools/basic_tools.py` | Tools = function + schema; includes a *safe* calculator (no `eval`) |
| `frameworks/` | The same agent rebuilt on LangGraph and smolagents, mapped back to `harness.py`'s 6 jobs |
| `examples/` | Runnable end-to-end agents |
| `evals/` | Tests + (soon) real agent evaluation |

## The 6 jobs of a harness (see `harness.py`)
1. Prompt construction  2. The loop  3. Parsing
4. Tool execution  5. Context management  6. Control (stop conditions)

## Syllabus / roadmap
- [x] Lesson 1 — What an agent is (Think → Act → Observe)
- [x] Lesson 2 — The harness (this repo's core)
- [x] Lesson 3 — Agent evals (`evals/`: outcome vs trajectory, efficiency, LLM-as-judge)
- [x] Lesson 4 — Frameworks: LangGraph & smolagents (map back to `harness.py`)
- [ ] Lesson 5 — Memory & context management at scale
- [ ] Lesson 6 — Multi-agent, RAG agents, failure modes
- [ ] Lesson 7 — Interview drills

## Key principles baked into the code
- **Native tool-calling > hand-parsing JSON** — move parsing to the provider.
- **Inject the model** — makes the harness testable in isolation.
- **Always bound the loop** — `max_steps` prevents infinite/expensive runs.
- **Feed errors back to the model** — let it recover instead of crashing.
- **Trace everything** — you cannot evaluate what you cannot observe.
