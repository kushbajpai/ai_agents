"""
BASIC: run every prompt formula in prompts/formulas.py once, on a tiny
input, and print the assembled prompt. No model call here -- the point of
this example is the prompt CONSTRUCTION, not the generation. Compare to
run_rag_basic.py, which is the first place these formulas feed a real
(fake) generation step.

Run from the repo root:  python -m examples.run_prompt_formulas
"""

from prompts.formulas import (
    role_task_format, few_shot, chain_of_thought, rag_answer_prompt,
    critique_and_revise, notes_to_post, linkedin_profile_review_prompt,
)

print("=== role_task_format ===")
print(role_task_format(
    role="a senior code reviewer",
    task="review this pull request diff for security issues",
    output_format="a bulleted list of findings, most severe first",
))

print("\n=== few_shot ===")
print(few_shot(
    instruction="Classify the sentiment as positive or negative.",
    examples=[("This product changed my life!", "positive"),
              ("Broke after one day.", "negative")],
    query="Works fine, nothing special.",
))

print("\n=== chain_of_thought ===")
print(chain_of_thought("A train leaves at 60mph, another at 40mph, 200 miles apart, heading toward each other. When do they meet?"))

print("\n=== rag_answer_prompt ===")
print(rag_answer_prompt(
    question="What are the 6 jobs of a harness?",
    context_chunks=["A harness has 6 jobs: prompt, loop, parsing, tool execution, context, control."],
))

print("\n=== critique_and_revise ===")
print(critique_and_revise(
    draft="Our product is really good and you should buy it because it's great.",
    rubric="Specific, concrete claims only. No vague adjectives like 'good' or 'great'.",
))

print("\n=== notes_to_post ===")
print(notes_to_post(
    notes="Shipped the new RAG pipeline today, cut hallucination rate in half.",
    voice_examples=["Shipped something today. Small win, but it matters.",
                     "Six months ago this didn't work. Today it does."],
))

print("\n=== linkedin_profile_review_prompt ===")
print(linkedin_profile_review_prompt(
    headline="Software Engineer",
    summary="I build backend systems and enjoy solving hard problems.",
    target_keywords=["Python", "distributed systems", "LLM agents"],
))
