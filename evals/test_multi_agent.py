"""Tests for multi_agent/patterns.py.

Run:  python -m evals.test_multi_agent
"""

from agent.harness import Agent
from agent.fake_llm import make_scripted_llm
from tools.basic_tools import CALCULATOR
from multi_agent.patterns import delegate_tool, run_pipeline, writer_critic_loop, total_steps


def final(text):
    return Agent(make_scripted_llm([{"type": "final", "text": text}]), [], "x")


def test_delegate_returns_only_worker_final_output():
    worker = Agent(make_scripted_llm([
        {"type": "tool_use", "tool": "calculator", "args": {"expression": "2+2"}},
        {"type": "final", "text": "4"}]), [CALCULATOR], "math")
    tool = delegate_tool("ask", "d", worker)
    assert tool.func(task="2+2") == "4"  # worker's trace is not leaked


def test_supervisor_uses_worker_as_tool():
    worker = final("42")
    sup = Agent(make_scripted_llm([
        {"type": "tool_use", "tool": "ask", "args": {"task": "q"}},
        {"type": "final", "text": "done"}]),
        [delegate_tool("ask", "d", worker)], "sup")
    r = sup.run("go")
    assert r.output == "done" and r.steps[0].observation == "42"


def test_pipeline_passes_output_forward():
    out, results = run_pipeline([final("A"), final("B")], "start")
    assert out == "B" and len(results) == 2 and total_steps(results) == 2


def test_writer_critic_approves_after_revision():
    w = Agent(make_scripted_llm([{"type": "final", "text": "v1"},
                                 {"type": "final", "text": "v2"}]), [], "w")
    c = Agent(make_scripted_llm([{"type": "final", "text": "REVISE"},
                                 {"type": "final", "text": "APPROVE"}]), [], "c")
    assert writer_critic_loop(w, c, "t") == ("v2", 2)


def test_writer_critic_is_bounded():
    w = Agent(make_scripted_llm([{"type": "final", "text": "v"}] * 10), [], "w")
    c = Agent(make_scripted_llm([{"type": "final", "text": "REVISE"}] * 10), [], "c")
    _, rounds = writer_critic_loop(w, c, "t", max_rounds=2)
    assert rounds == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all multi-agent tests passed")
