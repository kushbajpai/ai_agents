"""
The same task as run_math_agent.py, on LangGraph, with ZERO API keys.

Task: "What is (12 * 8) then add 100?"  -> agent calls calculator twice.

Run from the repo root:  python -m examples.run_langgraph_agent
"""

from langchain_core.messages import HumanMessage

from frameworks.langgraph_version import build_graph, ScriptedChatModel, calculator, web_search

SYSTEM = "You are a helpful agent. Use tools to compute answers step by step."

# Same trajectory as run_math_agent.py's script, expressed as LangChain
# AIMessage kwargs instead of harness.py's {"type": ..., ...} dicts.
script = [
    {"content": "First multiply 12 by 8.",
     "tool_calls": [{"name": "calculator", "args": {"expression": "12 * 8"}, "id": "call_1"}]},
    {"content": "Now add 100 to the result.",
     "tool_calls": [{"name": "calculator", "args": {"expression": "96 + 100"}, "id": "call_2"}]},
    {"content": "The answer is 196."},
]

app = build_graph(
    model=ScriptedChatModel(script),
    tools=[calculator, web_search],
    system_prompt=SYSTEM,
    max_steps=10,
)

result = app.invoke({
    "messages": [HumanMessage(content="What is (12 * 8) then add 100?")],
    "step_count": 0,
    "stop_reason": None,
})

print("FINAL:", result["messages"][-1].content)
print("STOPPED:", result["stop_reason"], "| steps:", result["step_count"])
print("\n--- TRACE ---")
i = 0
for m in result["messages"]:
    if getattr(m, "tool_calls", None):
        i += 1
        call = m.tool_calls[0]
        print(f"{i}. think: {m.content}\n   act: {call['name']}({call['args']})", end="")
    elif type(m).__name__ == "ToolMessage":
        print(f" -> {m.content}")
    elif type(m).__name__ == "AIMessage" and m.content:
        i += 1
        print(f"{i}. final. think: {m.content}")
