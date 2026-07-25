"""Tests for rag/embeddings.py, rag/retriever.py, and rag/pipeline.py.

Run:  python -m evals.test_rag
"""

from rag.embeddings import embed, cosine_similarity
from rag.retriever import Retriever, chunk_text
from rag.pipeline import naive_rag, advanced_rag, modular_rag, rewrite_query, is_grounded


def test_embed_is_deterministic():
    assert embed("hello world") == embed("hello world")


def test_identical_text_has_similarity_one():
    v = embed("agents and tools")
    assert abs(cosine_similarity(v, v) - 1.0) < 1e-9


def test_unrelated_text_has_lower_similarity_than_identical():
    a = embed("agents and tools and harnesses")
    b = embed("agents and tools and harnesses")
    c = embed("bananas grow on trees in the tropics")
    assert cosine_similarity(a, b) > cosine_similarity(a, c)


def test_chunk_text_respects_overlap():
    words = " ".join(f"w{i}" for i in range(30))
    chunks = chunk_text(words, size=10, overlap=2)
    first_tail = chunks[0].split()[-2:]
    second_head = chunks[1].split()[:2]
    assert first_tail == second_head


def test_chunk_text_rejects_overlap_not_smaller_than_size():
    try:
        chunk_text("a b c", size=5, overlap=5)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_retriever_returns_most_relevant_chunk_first():
    r = Retriever()
    r.index("the harness has six jobs including parsing and control", "a")
    r.index("bananas and other tropical fruit", "b")
    hits = r.retrieve("what are the harness jobs")
    assert hits and "harness" in hits[0].text


def test_retriever_with_no_indexed_docs_returns_empty():
    r = Retriever()
    assert r.retrieve("anything") == []


def _fake_generate(prompt: str) -> str:
    return "harness has 6 jobs [1]" if "harness" in prompt.lower() else "not found"


def test_naive_rag_grounds_answer_in_retrieved_chunks():
    r = Retriever()
    r.index("the harness has six jobs: prompt, loop, parsing, tools, context, control", "a")
    result = naive_rag("harness jobs", r, _fake_generate)
    assert is_grounded(result.answer, result.chunks)


def test_rewrite_query_expands_short_queries_only():
    assert rewrite_query("rag") != "rag"
    assert rewrite_query("what are the harness jobs today") == "what are the harness jobs today"


def test_modular_rag_matches_advanced_rag_by_default():
    r = Retriever()
    r.index("the harness has six jobs: prompt, loop, parsing, tools, context, control", "a")
    a = advanced_rag("harness jobs", r, _fake_generate)
    m = modular_rag("harness jobs", r, _fake_generate)
    assert a.answer == m.answer


def test_is_grounded_fails_closed_on_empty_context():
    assert is_grounded("anything", []) is False


def test_failure_mode_off_topic_query_is_not_grounded():
    r = Retriever()
    r.index("the harness has six jobs", "a")
    result = naive_rag("completely unrelated topic about weather forecasting models", r, _fake_generate)
    assert not is_grounded(result.answer, result.chunks)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all rag tests passed")
