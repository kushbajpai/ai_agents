"""
Run a multi-step agent end-to-end with ZERO API keys, using the scripted LLM.

Task: "What is (12 * 8) then add 100?"  -> agent calls calculator twice.

Run from the repo root:  python -m examples.run_math_agent
"""

from agent.harness import Agent
from agent.fake_llm import make_scripted_llm
from tools.basic_tools import CALCULATOR, WEB_SEARCH

SYSTEM = "You are a helpful agent. Use tools to compute answers step by step."

# Pretend the model reasons through two calculator calls, then answers.
script = [
    {"type": "tool_use", "tool": "calculator", "args": {"expression": "12 * 8"},
     "thought": "First multiply 12 by 8."},
    {"type": "tool_use", "tool": "calculator", "args": {"expression": "96 + 100"},
     "thought": "Now add 100 to the result."},
    {"type": "final", "text": "The answer is 196.",
     "thought": "I have the final value."},
]

agent = Agent(
    llm_call=make_scripted_llm(script),
    tools=[CALCULATOR, WEB_SEARCH],
    system_prompt=SYSTEM,
    max_steps=10,
)

result = agent.run("What is (12 * 8) then add 100?")

print("FINAL:", result.output)
print("STOPPED:", result.stopped_reason, "| steps:", result.num_steps)
print("\n--- TRACE ---")
for i, s in enumerate(result.steps, 1):
    if s.tool:
        print(f"{i}. think: {s.thought}\n   act: {s.tool}({s.args}) -> {s.observation}")
    else:
        print(f"{i}. final. think: {s.thought}")
