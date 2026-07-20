"""
The same math agent, rebuilt on smolagents.

Lesson 4: mapping the 6 harness jobs onto smolagents' `ToolCallingAgent`:

  1. Prompt construction -> built FOR you. `MultiStepAgent.initialize_system_prompt`
                             renders a template that lists every tool's name,
                             description and args (parsed from each @tool
                             function's docstring) -- you never touch a
                             messages list directly.
  2. The loop             -> `MultiStepAgent.run`'s internal step loop
                             (you don't write it -- contrast with LangGraph,
                             where you wire the loop yourself as a graph)
  3. Parsing              -> `ChatMessage.tool_calls`, structured, same
                             "native tool-calling" principle as harness.py
  4. Tool execution       -> `execute_tool_call`; failures raise a typed
                             `AgentToolExecutionError` that gets caught and
                             fed back to the model as the next observation
  5. Context management   -> `agent.memory.steps` (a list of `ActionStep`s)
  6. Control              -> `max_steps` constructor arg -- BUT verified
                             behavior differs from the raw harness: instead
                             of just halting, hitting max_steps triggers one
                             extra FORCED call (`provide_final_answer`) asking
                             the model for its best answer given everything
                             so far, rather than returning a bare "stopped"
                             sentinel. Different philosophy: never return
                             nothing if you can help it.

`ToolCallingAgent` is the direct 1:1 analog of harness.py (JSON tool calls,
one call per step). `CodeAgent` -- smolagents' actual differentiator -- has
the model emit executable Python instead of a JSON action; see
`build_code_agent_demo` at the bottom, and the security note there.

There is no formal `Model` ABC method you must literally subclass to plug in
a model in the harness sense -- but smolagents IS more prescriptive than the
raw harness here: `Model` is a real base class you must subclass and
implement `.generate()` on (see `ScriptedModel` below), not a bare duck-typed
callable like `agent/fake_llm.py`'s `make_scripted_llm`.
"""

from __future__ import annotations
from typing import Any

from smolagents import CodeAgent, ToolCallingAgent, tool
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole, Model

from tools.basic_tools import calculator as _calculator, web_search as _web_search


# ---------------------------------------------------------------------------
# Same underlying logic as tools/basic_tools.py, wrapped with smolagents'
# @tool decorator. Note the contrast with harness.py/langgraph_version.py:
# here the schema is PARSED FROM THE DOCSTRING's "Args:" section instead of
# being handed an explicit JSON-schema dict. Same tool, three schema styles.
# ---------------------------------------------------------------------------
@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression.

    Args:
        expression: The arithmetic expression to evaluate, e.g. '2 * (3 + 4)'.
    """
    return _calculator(expression)


@tool
def web_search(query: str) -> str:
    """Search the web for a query and return a text snippet.

    Args:
        query: The search query.
    """
    return _web_search(query)


# ---------------------------------------------------------------------------
# smolagents' scripted fake model. Unlike LangGraph (any object with the
# right method shape works), smolagents requires actually subclassing
# `Model` and implementing `generate()` -- it's checked via inheritance, not
# duck typing.
# ---------------------------------------------------------------------------
class ScriptedModel(Model):
    def __init__(self, script: list[dict[str, Any]]):
        super().__init__()
        self.script = script
        self.i = 0

    def generate(
        self,
        messages,
        stop_sequences=None,
        response_format=None,
        tools_to_call_from=None,
        **kwargs,
    ) -> ChatMessage:
        if self.i >= len(self.script):
            return ChatMessage(role=MessageRole.ASSISTANT, content="(script exhausted)")
        step = self.script[self.i]
        self.i += 1
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=step.get("content"),
            tool_calls=[
                ChatMessageToolCall(
                    id=f"call_{self.i}",
                    type="function",
                    function=ChatMessageToolCallFunction(
                        name=step["name"], arguments=step["arguments"]
                    ),
                )
            ],
        )


def build_agent(script: list[dict[str, Any]], tools: list, max_steps: int = 10) -> ToolCallingAgent:
    """The smolagents equivalent of `Agent(llm_call, tools, system_prompt, max_steps)`.

    Note there's no `system_prompt` parameter here -- ToolCallingAgent builds
    its own from a template plus each tool's docstring (job 1, done for you).
    """
    return ToolCallingAgent(
        tools=tools,
        model=ScriptedModel(script),
        max_steps=max_steps,
        verbosity_level=-1,  # we print our own harness-style trace instead
    )


# ---------------------------------------------------------------------------
# CodeAgent: smolagents' real differentiator. The model doesn't emit one JSON
# tool call per step -- it emits a Python code block, executed in a
# restricted local interpreter (variables persist between steps, so it can
# chain multiple tool calls -- and even control flow -- into ONE action).
#
# Interview point: this is the same tension as tools/basic_tools.py's
# calculator. That file's comment says "never use eval() on model output" and
# hand-rolls a whitelisted AST walker instead. CodeAgent's LocalPythonExecutor
# does the same thing at a larger scale -- an AST-based interpreter that
# restricts which builtins/imports/attributes are reachable, rather than
# calling exec()/eval() on raw model output. Same principle, bigger surface
# area, which is exactly why CodeAgent needs a *sandboxed* executor
# (`executor_type="local"|"e2b"|"docker"|...`) where ToolCallingAgent doesn't.
# ---------------------------------------------------------------------------
def build_code_agent_demo(script: list[str], tools: list, max_steps: int = 5) -> CodeAgent:
    class ScriptedCodeModel(Model):
        def __init__(self, script: list[str]):
            super().__init__()
            self.script = script
            self.i = 0

        def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
            text = self.script[self.i]
            self.i += 1
            return ChatMessage(role=MessageRole.ASSISTANT, content=text)

    return CodeAgent(
        tools=tools,
        model=ScriptedCodeModel(script),
        max_steps=max_steps,
        code_block_tags="markdown",  # ```py ... ``` fences, parsed via regex -- job 3 IS regex here
        verbosity_level=-1,
    )
