"""Tests for memory/knowledge_base.py and memory/context_manager.py.

Run:  python -m evals.test_memory
"""

import os
import tempfile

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


def test_save_and_load_round_trips_notes():
    kb = KnowledgeBase()
    kb.add("first note", tags=("a", "b"))
    kb.add("second note", tags=("c",))

    path = os.path.join(tempfile.gettempdir(), "test_kb_round_trip.json")
    try:
        kb.save(path)
        loaded = KnowledgeBase.load(path)
        assert len(loaded) == 2
        assert [n.text for n in loaded.search("first")] == ["first note"]
        assert loaded.by_tag("c")[0].text == "second note"
    finally:
        os.remove(path)


def test_load_continues_id_sequence_after_max_saved_id():
    kb = KnowledgeBase()
    kb.add("only note")  # id 1

    path = os.path.join(tempfile.gettempdir(), "test_kb_id_sequence.json")
    try:
        kb.save(path)
        loaded = KnowledgeBase.load(path)
        new_note = loaded.add("appended after loading")
        assert new_note.id == 2
    finally:
        os.remove(path)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all memory tests passed")
