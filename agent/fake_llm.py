"""
A scripted, deterministic 'LLM' so you can run and TEST the harness with no API
key, no cost, and no flakiness.

Why this matters for evals (Lesson 3): agents are non-deterministic, which makes
them hard to test. One powerful technique is to make the *model* deterministic in
tests (fake or replayed responses) so you can unit-test the HARNESS in isolation —
does it parse actions, execute tools, feed observations back, and stop correctly?
Separate 'is my scaffolding correct?' from 'is the model smart enough?'.
"""

from __future__ import annotations
from typing import Callable


def make_scripted_llm(script: list[dict]) -> Callable:
    """`script` is a list of responses the fake model returns, in order.

    Each item is either:
      {"type": "tool_use", "tool": "calculator", "args": {...}, "thought": "..."}
      {"type": "final", "text": "the answer", "thought": "..."}
    """
    calls = {"i": 0}

    def llm_call(messages, tools):
        i = calls["i"]
        calls["i"] += 1
        if i >= len(script):
            return {"type": "final", "text": "(script exhausted)"}
        return script[i]

    return llm_call


# A real adapter would look like this (pseudocode; needs `anthropic` + API key):
#
# import anthropic
# client = anthropic.Anthropic()
# def anthropic_llm_call(messages, tools):
#     resp = client.messages.create(
#         model="claude-sonnet-4-6", max_tokens=1024,
#         system=messages[0]["content"],
#         messages=messages[1:], tools=tools,
#     )
#     for block in resp.content:
#         if block.type == "tool_use":
#             return {"type": "tool_use", "tool": block.name,
#                     "args": block.input, "thought": ""}
#     return {"type": "final", "text": resp.content[0].text}
