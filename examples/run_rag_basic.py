"""
BASIC: the minimum viable RAG pipeline -- one document, one query, naive_rag
only. No reranking, no query rewriting, no agent loop. Read this one first;
run_rag_agent.py builds naive -> advanced -> modular -> a RAG agent ->
a failure mode on top of exactly what's here.

Run from the repo root:  python -m examples.run_rag_basic
"""

from rag.retriever import Retriever
from rag.pipeline import naive_rag

retriever = Retriever()
retriever.index(
    "RAG combines retrieval with generation: fetch relevant chunks from a "
    "corpus, then condition the model's answer on them, instead of relying "
    "on the model's frozen parametric memory.",
    source="rag_notes.md",
)


def fake_generate(prompt: str) -> str:
    # A real system passes `prompt` to an LLM. Here we just prove the
    # pipeline wired the retrieved chunk into the prompt correctly.
    return "RAG combines retrieval with generation to reduce hallucination. [1]"


result = naive_rag("what is RAG", retriever, fake_generate)

print("ANSWER:", result.answer)
print("\nRETRIEVED CHUNK(S):")
for c in result.chunks:
    print(f"  [{c.id}] ({c.source}) {c.text}")
print("\nFULL PROMPT SENT TO THE MODEL:\n")
print(result.prompt)
