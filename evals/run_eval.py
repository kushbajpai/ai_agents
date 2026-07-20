"""
Run the whole agent against the eval task set and print a report.

    python -m evals.run_eval

This is the loop you run on EVERY change to prompt / tools / model. If the
pass rate drops, you've regressed — before you ship, not after.
"""

from agent.harness import Agent
from agent.fake_llm import make_scripted_llm
from tools.basic_tools import CALCULATOR, WEB_SEARCH
from evals.tasks import TASKS
from evals.scorers import score_run

SYSTEM = "You are a helpful agent. Use tools to compute answers step by step."


def run():
    passed = 0
    print(f"Running {len(TASKS)} eval tasks\n" + "=" * 60)

    for task in TASKS:
        agent = Agent(
            llm_call=make_scripted_llm(task.script),
            tools=[CALCULATOR, WEB_SEARCH],
            system_prompt=SYSTEM,
            max_steps=10,
        )
        result = agent.run(task.prompt)
        score = score_run(result, task)
        passed += int(score.passed)

        status = "PASS" if score.passed else "FAIL"
        print(f"[{status}] {task.id}")
        print(f"        output: {result.output!r}")
        print(f"        {score.detail}\n")

    rate = passed / len(TASKS)
    print("=" * 60)
    print(f"PASS RATE: {passed}/{len(TASKS)}  ({rate:.0%})")
    print("\nRead the failures above: one is a WRONG answer (outcome fail),")
    print("one is a CORRECT answer via a WASTEFUL path (trajectory fail).")
    print("Outcome alone would have missed the second — that's why you need both.")


if __name__ == "__main__":
    run()
