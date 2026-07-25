"""Tests for memory/knowledge_base.py and memory/context_manager.py.

Run:  python -m evals.test_memory
"""

from agent.harness import Step
from memory.knowledge_base import KnowledgeBase
from memory.context_manager import ContextManager, summarize


def test_add_assigns_incrementing_ids():
    kb = KnowledgeBase()
    a = kb.add("first note")
    b = kb.add("second note")
    assert a.id == 1 and b.id == 2 and len(kb) == 2


def test_by_tag_filters_case_insensitively():
    kb = KnowledgeBase()
    kb.add("note about rag", tags=("RAG",))
    kb.add("unrelated note", tags=("memory",))
    assert len(kb.by_tag("rag")) == 1


def test_search_ranks_by_keyword_overlap():
    kb = KnowledgeBase()
    kb.add("the harness has six jobs")
    kb.add("completely unrelated text about cooking")
    hits = kb.search("harness jobs")
    assert hits[0].text.startswith("the harness")


def test_search_returns_empty_for_no_match():
    kb = KnowledgeBase()
    kb.add("something")
    assert kb.search("zzz_no_match") == []


def test_context_manager_keeps_recent_verbatim():
    steps = [Step(None, "calculator", {"expression": str(i)}, str(i)) for i in range(10)]
    cm = ContextManager(keep_recent=3)
    summary, recent = cm.window(steps)
    assert len(recent) == 3
    assert recent == steps[-3:]
    assert summary is not None and "7" in summary  # 7 earlier steps summarized


def test_context_manager_no_summary_when_under_limit():
    steps = [Step(None, "calculator", {}, "1")]
    cm = ContextManager(keep_recent=5)
    summary, recent = cm.window(steps)
    assert summary is None and recent == steps


def test_summarize_empty_is_empty_string():
    assert summarize([]) == ""


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all memory tests passed")
