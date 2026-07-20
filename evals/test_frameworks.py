"""
Same four behavioral tests as evals/test_harness.py, run against the
LangGraph and smolagents rebuilds in frameworks/. Same behavioral contract,
three different implementations -- if these pass, the framework rebuilds are
faithful to harness.py, not just superficially similar.

Run:  python -m pytest evals/test_frameworks.py -v
  or: python -m evals.test_frameworks
"""

from langchain_core.messages import HumanMessage

from frameworks.langgraph_version import build_graph, ScriptedChatModel, calculator as lg_calculator
from frameworks.smolagents_version import build_agent, calculator as smol_calculator

SYS = "test agent"


def _run_langgraph(script, max_steps=5):
    app = build_graph(ScriptedChatModel(script), [lg_calculator], SYS, max_steps=max_steps)
    return app.invoke({
        "messages": [HumanMessage(content="task")],
        "step_count": 0,
        "stop_reason": None,
    })


def test_langgraph_executes_tool_and_returns_final():
    script = [
        {"content": "", "tool_calls": [{"name": "calculator", "args": {"expression": "2+2"}, "id": "c1"}]},
        {"content": "4"},
    ]
    result = _run_langgraph(script)
    assert result["messages"][-1].content == "4"
    assert result["stop_reason"] == "final_answer"
    # ToolMessage right after the first AIMessage carries the observation.
    assert result["messages"][2].content == "4"


def test_langgraph_respects_max_steps():
    # A model that never finishes -> must be stopped by the graph.
    script = [
        {"content": "", "tool_calls": [{"name": "calculator", "args": {"expression": "1+1"}, "id": "c"}]}
    ] * 50
    result = _run_langgraph(script, max_steps=3)
    assert result["stop_reason"] == "max_steps"
    assert result["step_count"] == 3


def test_langgraph_recovers_from_unknown_tool():
    script = [
        {"content": "", "tool_calls": [{"name": "does_not_exist", "args": {}, "id": "c1"}]},
        {"content": "recovered"},
    ]
    result = _run_langgraph(script)
    assert "does_not_exist is not a valid tool" in result["messages"][2].content
    assert result["messages"][-1].content == "recovered"


def test_langgraph_recovers_from_tool_exception():
    script = [
        {"content": "", "tool_calls": [{"name": "calculator", "args": {"expression": "1/0 +"}, "id": "c1"}]},
        {"content": "handled"},
    ]
    result = _run_langgraph(script)
    assert "Error" in result["messages"][2].content
    assert result["messages"][-1].content == "handled"


def _run_smolagents(script, max_steps=5):
    agent = build_agent(script, tools=[smol_calculator], max_steps=max_steps)
    output = agent.run("task")
    steps = [s for s in agent.memory.steps if type(s).__name__ == "ActionStep"]
    return output, steps


def test_smolagents_executes_tool_and_returns_final():
    script = [
        {"content": "", "name": "calculator", "arguments": {"expression": "2+2"}},
        {"content": "", "name": "final_answer", "arguments": {"answer": "4"}},
    ]
    output, steps = _run_smolagents(script)
    assert output == "4"
    assert steps[0].observations == "4"
    assert steps[-1].error is None


def test_smolagents_respects_max_steps():
    script = [{"content": "", "name": "calculator", "arguments": {"expression": "1+1"}}] * 50
    output, steps = _run_smolagents(script, max_steps=3)
    # Unlike the raw harness, smolagents doesn't just halt: hitting max_steps
    # triggers one extra FORCED call asking for a best-effort final answer.
    assert steps[-1].error is not None
    assert "Reached max steps" in str(steps[-1].error)
    assert len(steps) == 4  # 3 normal steps + 1 forced final-answer step


def test_smolagents_recovers_from_unknown_tool():
    script = [
        {"content": "", "name": "does_not_exist", "arguments": {}},
        {"content": "", "name": "final_answer", "arguments": {"answer": "recovered"}},
    ]
    output, steps = _run_smolagents(script)
    assert "Unknown tool" in str(steps[0].error)
    assert output == "recovered"


def test_smolagents_recovers_from_tool_exception():
    script = [
        {"content": "", "name": "calculator", "arguments": {"expression": "1/0 +"}},
        {"content": "", "name": "final_answer", "arguments": {"answer": "handled"}},
    ]
    output, steps = _run_smolagents(script)
    assert "Error executing tool" in str(steps[0].error)
    assert output == "handled"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all framework tests passed")
