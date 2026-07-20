"""
Scorers: the four ways we grade an agent run.

  1. OUTCOME     - did it reach the right end state?          (gold standard)
  2. TRAJECTORY  - did it take a sane path / right tools?     (catches luck & waste)
  3. EFFICIENCY  - did it stay within a step/cost budget?     (guardrail)
  4. LLM-AS-JUDGE- for open-ended answers with no string match (scalable, biased)

Real systems combine these: outcome where you CAN define success, trajectory
where outcome hides problems, efficiency always, and a judge for free-form text.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable

from agent.harness import Result
from evals.tasks import EvalTask


@dataclass
class Score:
    outcome: bool
    trajectory: bool
    efficiency: bool
    judge: float          # 0.0 - 1.0
    detail: str

    @property
    def passed(self) -> bool:
        # A task "passes" only if it's correct AND took a sane path AND was
        # within budget. Tune this policy to your product's tolerance.
        return self.outcome and self.trajectory and self.efficiency


# --- 1. Outcome -----------------------------------------------------------
def score_outcome(result: Result, task: EvalTask) -> bool:
    return task.expected_output_contains.lower() in result.output.lower()


# --- 2. Trajectory --------------------------------------------------------
def score_trajectory(result: Result, task: EvalTask) -> bool:
    used = [s.tool for s in result.steps if s.tool is not None]
    # Exact tool sequence match. Looser variants: subset, or "no forbidden
    # tools", or "no repeated identical calls". Pick per task.
    return used == task.expected_tools


# --- 3. Efficiency --------------------------------------------------------
def score_efficiency(result: Result, task: EvalTask) -> bool:
    tool_steps = sum(1 for s in result.steps if s.tool is not None)
    return tool_steps <= task.max_steps_budget


# --- 4. LLM-as-judge ------------------------------------------------------
# In production `judge_llm` is a real model call with a rubric prompt.
# Here it's a deterministic mock so the eval runs free + repeatably.
def mock_judge(output: str, rubric: str) -> float:
    """Toy judge: full marks if the output looks like a confident numeric
    answer, partial otherwise. Stands in for a real rubric-graded LLM call."""
    has_number = any(ch.isdigit() for ch in output)
    is_confident = any(w in output.lower() for w in ("answer", "is", "it's"))
    return 1.0 if (has_number and is_confident) else 0.5 if has_number else 0.0


def score_run(result: Result, task: EvalTask,
              judge: Callable[[str, str], float] = mock_judge) -> Score:
    outcome = score_outcome(result, task)
    trajectory = score_trajectory(result, task)
    efficiency = score_efficiency(result, task)
    j = judge(result.output, task.judge_rubric)
    tool_steps = sum(1 for s in result.steps if s.tool is not None)
    detail = (f"outcome={'✓' if outcome else '✗'} "
              f"trajectory={'✓' if trajectory else '✗'} "
              f"efficiency={'✓' if efficiency else '✗'} "
              f"(used {tool_steps}/{task.max_steps_budget} tool steps) "
              f"judge={j:.1f}")
    return Score(outcome, trajectory, efficiency, j, detail)
