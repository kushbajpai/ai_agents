"""
BASIC: review a LinkedIn profile for keyword coverage using
prompts.formulas.linkedin_profile_review_prompt -- the same idea as the
reel's LinkedIn-profile-optimization prompts, minus the SaaS wrapper.

Run from the repo root:  python -m examples.run_career_tools_basic
"""

from prompts.formulas import linkedin_profile_review_prompt

HEADLINE = "Software Engineer"
SUMMARY = "I build backend systems and enjoy solving hard problems."
TARGET_KEYWORDS = ["Python", "distributed systems", "LLM agents", "RAG"]

prompt = linkedin_profile_review_prompt(HEADLINE, SUMMARY, TARGET_KEYWORDS)
print("PROMPT SENT TO THE MODEL:\n")
print(prompt)


def fake_reviewer(prompt: str, keywords: list[str], summary: str, headline: str) -> str:
    # Stand-in for an LLM call: a real reviewer would read the prompt and
    # reason about coverage. This just checks literal substring presence,
    # which is close to what an ATS keyword filter itself does.
    lines = []
    haystack = f"{headline} {summary}".lower()
    for kw in keywords:
        status = "COVERED" if kw.lower() in haystack else "MISSING"
        lines.append(f"{kw}: {status}")
    lines.append("Headline rewrite: \"Software Engineer -- Python, Distributed "
                  "Systems, LLM Agents & RAG\"")
    lines.append("Summary rewrite: \"I build backend systems in Python, including "
                  "distributed systems and LLM agents with RAG pipelines.\"")
    return "\n".join(lines)


print("\nREVIEW OUTPUT:\n")
print(fake_reviewer(prompt, TARGET_KEYWORDS, SUMMARY, HEADLINE))
