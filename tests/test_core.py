"""Text handling, ranking and the memory rules (contradictions, history, forgetting, profiles)."""

import time

from smem.bm25 import bm25_rank
from smem.db import Database
from smem.extract import Fact, RuleExtractor, validate_facts
from smem.memory import MemoryStore
from smem.text import chunk_text, tokenize


def f(attr, value, single=True, kind="static", subject="user"):
    return Fact(subject, attr, value, f"{attr}: {value}", kind, single)


# ---- text ----------------------------------------------------------------
def test_chunks_overlap_and_cover_everything():
    words = [f"w{i}" for i in range(100)]
    chunks = chunk_text(" ".join(words), words=40, overlap=10)
    assert len(chunks) >= 3
    assert chunks[0].split()[0] == "w0" and chunks[-1].split()[-1] == "w99"
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]


def test_chunk_empty_text_gives_nothing():
    assert chunk_text("   \n\n ") == []


def test_tokenize_drops_stopwords_keeps_indian_scripts():
    assert tokenize("The cat and THE dog") == ["cat", "dog"]
    assert "कहानी" in tokenize("यह एक कहानी है")


def test_bm25_ranks_the_relevant_text_first_and_skips_zero_scores():
    docs = [(1, "fair use allows limited copying"), (2, "bananas are yellow"), (3, "fair dealing in India")]
    ranked = bm25_rank("fair use", docs)
    assert ranked[0][0] == 1
    assert 2 not in [i for i, _ in ranked]


# ---- extraction rules --------------------------------------------------------
def test_rule_extractor_reads_first_person_statements():
    facts = RuleExtractor().extract("My name is Priya. I live in Mumbai. I work at Acme Corp. I love filter coffee.")
    got = {(x.attribute, x.value) for x in facts}
    assert ("name", "Priya") in got and ("location", "Mumbai") in got
    assert ("employer", "Acme Corp") in got and ("likes", "filter coffee") in got


def test_validate_facts_drops_malformed_items():
    raw = [{"attribute": "location", "value": "Pune"}, {"attribute": "", "value": "x"}, "junk", {"value": "no attribute"},
           {"attribute": "Home City!!", "value": " Delhi ", "confidence": "9", "kind": "dynamic"}]
    out = validate_facts(raw)
    assert [(x.attribute, x.value) for x in out] == [("location", "Pune"), ("home_city", "Delhi")]
    assert out[1].confidence == 1.0 and out[1].kind == "dynamic"
    assert validate_facts({"not": "a list"}) == []


# ---- memory rules --------------------------------------------------------------
def test_new_value_replaces_old_for_single_attributes_and_history_is_kept(db: Database, tenant_a):
    tid, _ = tenant_a
    m = MemoryStore(db)
    m.apply(tid, "default", [f("location", "Mumbai")], at=100)
    counts = m.apply(tid, "default", [f("location", "Pune")], at=200)
    assert {k: v for k, v in counts.items() if k != "_new_ids"} == {"added": 1, "refreshed": 0, "superseded": 1}
    assert len(counts["_new_ids"]) == 1
    active = m.list(tid, "default")
    assert [r["value"] for r in active] == ["Pune"]
    hist = m.history(tid, "default", "user", "location")
    assert [(r["value"], r["status"]) for r in hist] == [("Mumbai", "superseded"), ("Pune", "active")]
    assert hist[1]["supersedes_id"] == hist[0]["id"]


def test_same_fact_again_refreshes_instead_of_duplicating(db, tenant_a):
    tid, _ = tenant_a
    m = MemoryStore(db)
    m.apply(tid, "default", [f("location", "Mumbai")], at=100)
    counts = m.apply(tid, "default", [f("location", " mumbai ")], at=300)
    assert {k: v for k, v in counts.items() if k != "_new_ids"} == {"added": 0, "refreshed": 1, "superseded": 0}
    assert counts["_new_ids"] == []
    assert len(m.list(tid, "default")) == 1 and m.list(tid, "default")[0]["last_seen_at"] == 300


def test_many_valued_attributes_keep_every_value(db, tenant_a):
    tid, _ = tenant_a
    m = MemoryStore(db)
    m.apply(tid, "default", [f("likes", "coffee", single=False), f("likes", "chai", single=False)])
    assert sorted(r["value"] for r in m.list(tid, "default")) == ["chai", "coffee"]


def test_forget_hides_the_memory_everywhere(db, tenant_a):
    tid, _ = tenant_a
    m = MemoryStore(db)
    m.apply(tid, "default", [f("employer", "Acme")])
    mid = m.list(tid, "default")[0]["id"]
    assert m.forget(tid, "default", mid) is True
    assert m.forget(tid, "default", mid) is False
    assert m.list(tid, "default") == [] and m.search(tid, "default", "Acme") == []
    assert m.history(tid, "default", "user", "employer") == []


def test_profile_splits_lasting_facts_from_recent_activity(db, tenant_a):
    tid, _ = tenant_a
    m = MemoryStore(db)
    now = time.time()
    m.apply(tid, "default", [f("location", "Pune")], at=now)
    m.apply(tid, "default", [f("current_focus", "a podcast", kind="dynamic")], at=now - 2 * 86400)
    m.apply(tid, "default", [f("old_project", "a book", kind="dynamic")], at=now - 90 * 86400)
    p = m.profile(tid, "default", dynamic_days=30, at=now)
    assert p["static"] == ["location: Pune"]
    assert p["dynamic"] == ["current_focus: a podcast"]


def test_subjects_are_kept_apart(db, tenant_a):
    tid, _ = tenant_a
    m = MemoryStore(db)
    m.apply(tid, "default", [f("location", "Pune", subject="Priya"), f("location", "Delhi", subject="Ravi")])
    assert len(m.list(tid, "default")) == 2
    assert m.profile(tid, "default", "Priya")["static"] == ["location: Pune"]
