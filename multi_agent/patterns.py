"""
Lesson 8: multi-agent systems, built on the same Agent harness.

Three patterns, each a few lines because an agent is just a callable:

  1. Orchestrator-worker  - a supervisor agent calls worker agents AS TOOLS.
  2. Pipeline (handoff)   - agents run in sequence, each gets the previous output.
  3. Writer/critic loop   - one agent drafts, another reviews, bounded by rounds.

Key ideas:
  * Context isolation: a worker's whole trace stays private; the supervisor
    only sees its final answer. This keeps the supervisor's context small.
  * Cost: every extra agent multiplies LLM calls. Use multi-agent only when a
    single agent's context or tool set gets too big/confused.
  * Always bound loops (max_rounds), exactly like max_steps in the harness.
"""

from __future__ import annotations
from typing import Callable

from agent.harness import Agent, Tool, Result


def delegate_tool(name: str, description: str, worker: Agent) -> Tool:
    """Wrap a worker Agent as a Tool so a supervisor can call it."""
    def run(task: str) -> str:
        return worker.run(task).output

    return Tool(
        name=name,
        description=description,
        func=run,
        parameters={
            "type": "object",
            "properties": {"task": {"type": "string"}},
            "required": ["task"],
        },
    )


def run_pipeline(agents: list[Agent], task: str) -> tuple[str, list[Result]]:
    """Sequential handoff: each agent's output becomes the next agent's task."""
    results: list[Result] = []
    current = task
    for agent in agents:
        result = agent.run(current)
        results.append(result)
        current = result.output
    return current, results


def writer_critic_loop(
    writer: Agent,
    critic: Agent,
    task: str,
    approved: Callable[[str], bool] = lambda review: review.strip().upper().startswith("APPROVE"),
    max_rounds: int = 3,
) -> tuple[str, int]:
    """Writer drafts, critic reviews; revise until approved or max_rounds.

    Returns (final_draft, rounds_used).
    """
    draft = writer.run(task).output
    for round_no in range(1, max_rounds + 1):
        review = critic.run(f"Review this draft:\n{draft}").output
        if approved(review):
            return draft, round_no
        draft = writer.run(f"{task}\nRevise using this feedback: {review}\nDraft: {draft}").output
    return draft, max_rounds


def total_steps(results: list[Result]) -> int:
    """Aggregate cost signal across agents (trace everything, Lesson 3)."""
    return sum(r.num_steps for r in results)
