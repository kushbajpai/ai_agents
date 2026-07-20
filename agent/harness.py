"""
The harness: the scaffolding that turns a text-predicting LLM into an acting agent.

This is the heart of every agent framework (LangGraph, smolagents, CrewAI...).
Everything they do is a more sophisticated version of the loop below.

The six jobs of a harness:
  1. Prompt construction  - assemble system prompt + tools + history
  2. The loop             - call the model until a stop condition
  3. Parsing              - turn model output into a structured action
  4. Tool execution       - run the action, capture the result
  5. Context management    - feed observations back; manage growing history
  6. Control              - max steps, stop conditions, error handling
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from typing import Callable, Any


# ---------------------------------------------------------------------------
# A Tool is just a Python function + a schema the model can understand.
# ---------------------------------------------------------------------------
@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., str]
    # JSON-schema of the arguments, so the model knows how to call it.
    parameters: dict[str, Any]

    def to_schema(self) -> dict:
        """The shape most tool-calling APIs (Anthropic/OpenAI) expect."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


# ---------------------------------------------------------------------------
# A trace: so we can SEE what the agent did. Critical for evals + debugging.
# You cannot evaluate what you cannot observe. (Lesson 3.)
# ---------------------------------------------------------------------------
@dataclass
class Step:
    thought: str | None
    tool: str | None
    args: dict | None
    observation: str | None


@dataclass
class Result:
    output: str
    steps: list[Step] = field(default_factory=list)
    stopped_reason: str = "final_answer"

    @property
    def num_steps(self) -> int:
        return len(self.steps)


# ---------------------------------------------------------------------------
# The harness itself.
#
# `llm_call` is a function you inject: (messages, tool_schemas) -> response.
# We keep it abstract so this harness works with ANY provider, or a fake LLM
# in tests. Dependency-injecting the model is what makes an agent testable.
# ---------------------------------------------------------------------------
class Agent:
    def __init__(
        self,
        llm_call: Callable[[list[dict], list[dict]], dict],
        tools: list[Tool],
        system_prompt: str,
        max_steps: int = 10,
    ):
        self.llm_call = llm_call
        self.tools = {t.name: t for t in tools}
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    def run(self, task: str) -> Result:
        # --- Job 1: prompt construction -----------------------------------
        messages = [{"role": "user", "content": task}]
        tool_schemas = [t.to_schema() for t in self.tools.values()]
        steps: list[Step] = []

        # --- Job 2 + 6: the loop, bounded by max_steps --------------------
        for _ in range(self.max_steps):
            response = self.llm_call(
                messages=[{"role": "system", "content": self.system_prompt}] + messages,
                tools=tool_schemas,
            )

            # --- Job 3: parsing ------------------------------------------
            # A well-behaved tool-calling API hands us structured actions,
            # so we don't hand-parse JSON out of free text. This is why
            # native tool-calling >> regex/JSON scraping.
            action = response  # {"type": "tool_use"|"final", ...}

            if action["type"] == "final":
                steps.append(Step(action.get("thought"), None, None, None))
                return Result(output=action["text"], steps=steps,
                              stopped_reason="final_answer")

            tool_name = action["tool"]
            args = action["args"]

            # Guard: model hallucinated a tool that doesn't exist.
            if tool_name not in self.tools:
                observation = f"Error: unknown tool '{tool_name}'."
            else:
                # --- Job 4: tool execution, with error handling ----------
                try:
                    observation = self.tools[tool_name].func(**args)
                except Exception as e:                     # noqa: BLE001
                    # Feeding the error BACK to the model lets it recover.
                    observation = f"Error running {tool_name}: {e}"

            steps.append(Step(action.get("thought"), tool_name, args, observation))

            # --- Job 5: context management -------------------------------
            # Append the action + its observation so the model sees results.
            messages.append({"role": "assistant", "content": json.dumps(action)})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        # --- Job 6: hit the ceiling without finishing ---------------------
        return Result(output="Stopped: reached max_steps without an answer.",
                      steps=steps, stopped_reason="max_steps")
