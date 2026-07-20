"""
An eval task SET. This is the thing you run on every change to prompt/tools/model.

Each task bundles:
  - the input prompt
  - a scripted model trajectory (so the whole eval is deterministic + free)
  - the expected OUTCOME (what a correct final answer must contain)
  - the expected TRAJECTORY (which tools, in order, a good run should use)
  - a STEP budget (cost/efficiency guardrail)

In a real system you'd swap the scripts for a real model and run each task N
times to measure reliability (pass@k / consistency), since agents are
non-deterministic. The structure is identical.
"""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class EvalTask:
    id: str
    prompt: str
    script: list[dict]
    expected_output_contains: str          # outcome check
    expected_tools: list[str] = field(default_factory=list)  # trajectory check
    max_steps_budget: int = 5              # efficiency guardrail
    judge_rubric: str = ""                 # for LLM-as-judge


TASKS: list[EvalTask] = [
    # --- A clean, correct, efficient run -----------------------------------
    EvalTask(
        id="math_two_step",
        prompt="What is (12 * 8) then add 100?",
        script=[
            {"type": "tool_use", "tool": "calculator", "args": {"expression": "12 * 8"}},
            {"type": "tool_use", "tool": "calculator", "args": {"expression": "96 + 100"}},
            {"type": "final", "text": "The answer is 196."},
        ],
        expected_output_contains="196",
        expected_tools=["calculator", "calculator"],
        max_steps_budget=3,
        judge_rubric="Answer should clearly state the numeric result 196.",
    ),

    # --- Correct OUTCOME but BAD TRAJECTORY --------------------------------
    # Right answer, but the agent wastes a pointless web_search first.
    # Outcome eval PASSES; trajectory eval CATCHES the waste. This is exactly
    # why you need both.
    EvalTask(
        id="math_wasteful",
        prompt="What is 5 * 5?",
        script=[
            {"type": "tool_use", "tool": "web_search", "args": {"query": "what is 5 times 5"}},
            {"type": "tool_use", "tool": "calculator", "args": {"expression": "5 * 5"}},
            {"type": "final", "text": "It's 25."},
        ],
        expected_output_contains="25",
        expected_tools=["calculator"],       # a good run needs ONLY calculator
        max_steps_budget=1,                   # and should fit in 1 tool step
        judge_rubric="Answer should state 25.",
    ),

    # --- WRONG OUTCOME (a regression) --------------------------------------
    # The model 'finalizes' with a wrong number. Outcome eval must FAIL.
    EvalTask(
        id="math_wrong",
        prompt="What is 10 + 10?",
        script=[
            {"type": "tool_use", "tool": "calculator", "args": {"expression": "10 + 10"}},
            {"type": "final", "text": "The answer is 21."},   # WRONG on purpose
        ],
        expected_output_contains="20",
        expected_tools=["calculator"],
        max_steps_budget=2,
        judge_rubric="Answer should state 20.",
    ),
]
