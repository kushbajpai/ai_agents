"""
The same math agent, rebuilt on LangGraph.

Lesson 4: every framework is a more sophisticated version of `agent/harness.py`.
This file maps each of the 6 harness jobs onto its LangGraph counterpart:

  1. Prompt construction -> `call_model` prepends a SystemMessage each turn
  2. The loop             -> the compiled graph's own execution engine, which
                             walks edges until it reaches END
  3. Parsing              -> automatic: `model.invoke(...)` returns an
                             AIMessage whose `.tool_calls` is already
                             structured (no hand-parsed JSON, same principle
                             as the raw harness's "native tool-calling" rule)
  4. Tool execution       -> `ToolNode`, with `handle_tool_errors=True`
  5. Context management   -> `AgentState.messages`, an `add_messages`-reduced
                             list (LangGraph's version of `messages.append`)
  6. Control              -> `step_count` in state + `should_continue`,
                             functionally identical to `for _ in
                             range(max_steps)` in the raw harness

Two gotchas found by actually running this against the installed versions
(langgraph 1.2.9 / langchain-core 1.4.9), not just recalled from docs:

  - `ToolNode`'s default `handle_tool_errors` only catches its own internal
    `ToolInvocationError` and RE-RAISES everything else. That silently
    breaks the "feed errors back to the model" principle unless you pass
    `handle_tool_errors=True` explicitly.
  - `add_messages` keys on `message.id`. Reusing the same message object
    across two node calls (e.g. a lazily-written fake model) makes LangGraph
    treat the second occurrence as an UPDATE, not an append. A scripted
    model must build a fresh message each call.
"""

from __future__ import annotations
from typing import Annotated, Any
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage, SystemMessage, BaseMessage
from langchain_core.tools import tool

from tools.basic_tools import calculator as _calculator, web_search as _web_search


# ---------------------------------------------------------------------------
# Same underlying logic as tools/basic_tools.py, wrapped for LangChain's
# native tool-calling format instead of harness.py's Tool dataclass. Only the
# schema adapter changes -- proof that tools are portable across harnesses.
# ---------------------------------------------------------------------------
@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '2 * (3 + 4)'."""
    return _calculator(expression)


@tool
def web_search(query: str) -> str:
    """Search the web for a query and return a text snippet."""
    return _web_search(query)


# ---------------------------------------------------------------------------
# State = job 5 (context management). `add_messages` is a reducer: instead of
# the node returning the full message list, it returns only the NEW messages
# and LangGraph appends them for you (keyed by message.id -- see gotcha above).
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int
    stop_reason: str | None


# ---------------------------------------------------------------------------
# A scripted, deterministic "model" -- the LangGraph analog of
# agent/fake_llm.py's make_scripted_llm. Any object exposing
# `.invoke(messages) -> AIMessage` can be dropped into `call_model` below;
# LangGraph itself never requires a specific base class here because we
# write the node function ourselves and control exactly what gets called.
# ---------------------------------------------------------------------------
class ScriptedChatModel:
    def __init__(self, script: list[dict[str, Any]]):
        self.script = script
        self.i = 0

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        if self.i >= len(self.script):
            return AIMessage(content="(script exhausted)")
        spec = self.script[self.i]
        self.i += 1
        # A fresh AIMessage every call -- see the id/reducer gotcha above.
        return AIMessage(**spec)


def build_graph(
    model: Any,
    tools: list,
    system_prompt: str,
    max_steps: int = 10,
):
    """The LangGraph equivalent of `Agent(llm_call, tools, system_prompt, max_steps)`."""

    # --- Job 4: tool execution, with error handling -----------------------
    tool_node = ToolNode(tools, handle_tool_errors=True)

    # --- Job 1 + 3: prompt construction + (automatic) parsing -------------
    def call_model(state: AgentState) -> dict:
        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=system_prompt)] + messages
        response = model.invoke(messages)
        update: dict = {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
        }
        if not getattr(response, "tool_calls", None):
            update["stop_reason"] = "final_answer"
        return update

    # --- Job 6: control -- the graph-native version of `for _ in
    # range(max_steps)`. LangGraph also has a blunter global `recursion_limit`
    # config knob, but that caps total node visits across the WHOLE graph,
    # not "agent steps" -- this explicit counter is the precise analog of
    # harness.py's `max_steps`.
    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        has_tool_calls = bool(getattr(last, "tool_calls", None))
        if has_tool_calls and state.get("step_count", 0) >= max_steps:
            return "max_steps"
        if has_tool_calls:
            return "tools"
        return "end"

    # Mirrors harness.py's `Result(stopped_reason="max_steps")` sentinel --
    # LangGraph itself does not generate one for you, you build it.
    def handle_max_steps(state: AgentState) -> dict:
        return {
            "messages": [AIMessage(content="Stopped: reached max_steps without an answer.")],
            "stop_reason": "max_steps",
        }

    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("tools", tool_node)
    graph.add_node("handle_max_steps", handle_max_steps)

    graph.add_edge(START, "call_model")
    graph.add_conditional_edges(
        "call_model",
        should_continue,
        {"tools": "tools", "max_steps": "handle_max_steps", "end": END},
    )
    graph.add_edge("tools", "call_model")
    graph.add_edge("handle_max_steps", END)

    return graph.compile()
