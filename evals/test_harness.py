"""
Harness tests. Run:  python -m pytest evals/ -v   (or just: python -m evals.test_harness)

KEY IDEA (Lesson 3 preview):
By injecting a *scripted* model, we test the HARNESS deterministically:
  - does it execute tools and feed observations back?
  - does it stop on a final answer?
  - does it respect max_steps?
  - does it recover from tool errors instead of crashing?
This isolates 'is my scaffolding correct?' from 'is the model smart?'.
"""

from agent.harness import Agent
from agent.fake_llm import make_scripted_llm
from tools.basic_tools import CALCULATOR

SYS = "test agent"


def test_executes_tool_and_returns_final():
    script = [
        {"type": "tool_use", "tool": "calculator", "args": {"expression": "2+2"}},
        {"type": "final", "text": "4"},
    ]
    agent = Agent(make_scripted_llm(script), [CALCULATOR], SYS, max_steps=5)
    r = agent.run("2+2?")
    assert r.output == "4"
    assert r.stopped_reason == "final_answer"
    assert r.steps[0].observation == "4"


def test_respects_max_steps():
    # A model that never finishes -> must be stopped by the harness.
    script = [{"type": "tool_use", "tool": "calculator",
               "args": {"expression": "1+1"}}] * 50
    agent = Agent(make_scripted_llm(script), [CALCULATOR], SYS, max_steps=3)
    r = agent.run("loop forever")
    assert r.stopped_reason == "max_steps"
    assert r.num_steps == 3


def test_recovers_from_unknown_tool():
    script = [
        {"type": "tool_use", "tool": "does_not_exist", "args": {}},
        {"type": "final", "text": "recovered"},
    ]
    agent = Agent(make_scripted_llm(script), [CALCULATOR], SYS, max_steps=5)
    r = agent.run("call a bad tool")
    assert "unknown tool" in r.steps[0].observation
    assert r.output == "recovered"


def test_recovers_from_tool_exception():
    script = [
        {"type": "tool_use", "tool": "calculator",
         "args": {"expression": "1/0 +"}},  # invalid -> raises
        {"type": "final", "text": "handled"},
    ]
    agent = Agent(make_scripted_llm(script), [CALCULATOR], SYS, max_steps=5)
    r = agent.run("break the tool")
    assert "Error" in r.steps[0].observation
    assert r.output == "handled"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all harness tests passed")
