"""
Context management at scale (Lesson 5): once an agent's transcript gets
long, you can't just keep appending messages forever -- cost grows, latency
grows, and old context can push the model past its window or drown the
signal in noise. The standard fix: keep RECENT turns verbatim and SUMMARIZE
the rest.

`summarize` is a deterministic, rule-based stand-in (same trick as
agent/fake_llm.py) so this is testable without an API call. A real system
would call an LLM here with a "summarize this transcript" prompt -- see
prompts/formulas.py, which has no ready-made one but role_task_format or
chain_of_thought compose into one easily.
"""

from __future__ import annotations
from agent.harness import Step


def summarize(steps: list[Step]) -> str:
    if not steps:
        return ""
    tool_counts: dict[str, int] = {}
    for s in steps:
        if s.tool:
            tool_counts[s.tool] = tool_counts.get(s.tool, 0) + 1
    parts = [f"{n}x {tool}" for tool, n in tool_counts.items()]
    return f"[summary of {len(steps)} earlier step(s): " + ", ".join(parts) + "]"


class ContextManager:
    """Keeps the last `keep_recent` steps verbatim; older ones collapse into
    one summary line. Call `.window(all_steps)` before building the next
    prompt instead of feeding the harness's full step history."""

    def __init__(self, keep_recent: int = 4):
        self.keep_recent = keep_recent

    def window(self, steps: list[Step]) -> tuple[str | None, list[Step]]:
        if len(steps) <= self.keep_recent:
            return None, steps
        older, recent = steps[:-self.keep_recent], steps[-self.keep_recent:]
        return summarize(older), recent
