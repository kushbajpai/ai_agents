"""
Multi-agent demo: a supervisor delegates to a math worker and a writer worker.

Run from the repo root:  python -m examples.run_multi_agent
"""

from agent.harness import Agent
from agent.fake_llm import make_scripted_llm
from tools.basic_tools import CALCULATOR
from multi_agent.patterns import delegate_tool, run_pipeline, writer_critic_loop

math_worker = Agent(
    make_scripted_llm([
        {"type": "tool_use", "tool": "calculator", "args": {"expression": "12 * (3 + 4)"}},
        {"type": "final", "text": "84"},
    ]),
    [CALCULATOR], "You are a math specialist.")

writer_worker = Agent(
    make_scripted_llm([{"type": "final", "text": "The total comes to 84 units."}]),
    [], "You write one clear sentence.")

supervisor = Agent(
    make_scripted_llm([
        {"type": "tool_use", "tool": "ask_math", "args": {"task": "12 * (3 + 4)"},
         "thought": "Need the number first."},
        {"type": "tool_use", "tool": "ask_writer", "args": {"task": "Report the result 84"},
         "thought": "Now phrase it."},
        {"type": "final", "text": "The total comes to 84 units."},
    ]),
    [delegate_tool("ask_math", "Delegate arithmetic to the math specialist.", math_worker),
     delegate_tool("ask_writer", "Delegate wording to the writer.", writer_worker)],
    "You are a supervisor. Delegate; do not compute yourself.")

result = supervisor.run("Compute 12 * (3 + 4) and report it in a sentence.")
print("ORCHESTRATOR FINAL:", result.output)
for s in result.steps:
    if s.tool:
        print(f"  {s.tool}({s.args}) -> {s.observation}")

print("\n--- pipeline ---")
a = Agent(make_scripted_llm([{"type": "final", "text": "outline: intro, body"}]), [], "planner")
b = Agent(make_scripted_llm([{"type": "final", "text": "full text from outline"}]), [], "writer")
out, results = run_pipeline([a, b], "write about agents")
print(out, "| agents:", len(results))

print("\n--- writer/critic ---")
w = Agent(make_scripted_llm([{"type": "final", "text": "draft v1"},
                             {"type": "final", "text": "draft v2"}]), [], "writer")
c = Agent(make_scripted_llm([{"type": "final", "text": "REVISE: add detail"},
                             {"type": "final", "text": "APPROVE"}]), [], "critic")
draft, rounds = writer_critic_loop(w, c, "explain harnesses")
print(f"final={draft!r} after {rounds} round(s)")
