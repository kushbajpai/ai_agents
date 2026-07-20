"""
The same task as run_math_agent.py, on smolagents' ToolCallingAgent, with
ZERO API keys.

Task: "What is (12 * 8) then add 100?"  -> agent calls calculator twice.

Run from the repo root:  python -m examples.run_smolagents_agent
"""

from frameworks.smolagents_version import build_agent, calculator, web_search

# Same trajectory as run_math_agent.py's script. Note there's no explicit
# "final" type here -- smolagents treats finishing as just another tool call,
# to its own built-in `final_answer` tool (job 6, smolagents' way).
script = [
    {"content": "First multiply 12 by 8.",
     "name": "calculator", "arguments": {"expression": "12 * 8"}},
    {"content": "Now add 100 to the result.",
     "name": "calculator", "arguments": {"expression": "96 + 100"}},
    {"content": "I have the final value.",
     "name": "final_answer", "arguments": {"answer": "The answer is 196."}},
]

agent = build_agent(script, tools=[calculator, web_search], max_steps=10)
result = agent.run("What is (12 * 8) then add 100?")

steps = [s for s in agent.memory.steps if type(s).__name__ == "ActionStep"]

print("FINAL:", result)
print("STOPPED:", "final_answer" if not steps[-1].error else "max_steps", "| steps:", len(steps))
print("\n--- TRACE ---")
for i, s in enumerate(steps, 1):
    call = s.model_output_message.tool_calls[0].function
    if call.name == "final_answer":
        print(f"{i}. final. think: {s.model_output_message.content}")
    else:
        print(f"{i}. think: {s.model_output_message.content}\n"
              f"   act: {call.name}({call.arguments}) -> {s.observations}")
