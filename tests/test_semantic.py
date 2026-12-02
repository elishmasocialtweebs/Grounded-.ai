"""Meaning-based search: stored vectors, fusion with keyword search, model changes and failures."""

import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from smem.api import create_app
from smem.config import Settings
from smem.embed import (EmbeddingError, FastEmbedEmbedder, HashEmbedder, OpenAICompatEmbedder, build_embedder, from_blob, to_blob)
from smem.extract import RuleExtractor
from smem.service import MemoryService, rrf
from tests.conftest import auth


class ConceptEmbedder:
    """A controlled stand-in for a real model: words from the same concept share one axis, like synonyms."""

    name = "concept:test"
    default_min_similarity = 0.3
    CONCEPTS = [{"stay", "live", "lives", "home", "reside", "pune", "city"}, {"coffee", "chai", "drink", "drinks", "beverage"}, {"tax", "filing", "deadline"}]

    def embed(self, texts):
        out = np.zeros((len(texts), len(self.CONCEPTS) + 1), dtype=np.float32)
        for r, t in enumerate(texts):
            words = {w.strip(".,?!:").lower() for w in t.split()}
            for c, group in enumerate(self.CONCEPTS):
                out[r, c] = len(words & group)
            out[r, -1] = 0.01
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / n


class BrokenEmbedder:
    name = "broken:1"
    default_min_similarity = 0.0

    def embed(self, texts):
        raise EmbeddingError("embedding failed: ConnectError")


@pytest.fixture()
def sem_client(db, settings):
    return TestClient(create_app(settings, db, RuleExtractor(), ConceptEmbedder()))


def test_rrf_rewards_items_found_by_both_rankings():
    scores = rrf([1, 2, 3], [3, 4, 1])
    assert scores[1] > scores[2] and scores[3] > scores[4] and scores[1] > scores[4]


def test_blob_round_trip_and_hash_embedder_is_normalised_and_deterministic():
    v = HashEmbedder().embed(["coffee in Pune", "coffee in Pune", "tax deadline"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert np.allclose(v[0], v[1]) and not np.allclose(v[0], v[2])
    assert np.allclose(from_blob(to_blob(v[0])), v[0])


def test_a_question_in_different_words_finds_the_fact_by_meaning(sem_client, tenant_a):
    _, k = tenant_a
    sem_client.post("/v1/memories", json={"text": "I live in Pune."}, headers=auth(k))
    sem_client.post("/v1/memories", json={"text": "I love chai."}, headers=auth(k))
    res = sem_client.post("/v1/search", json={"q": "where does she stay", "mode": "memories"}, headers=auth(k)).json()["results"]
    assert res and res[0]["text"] == "Lives in Pune." and res[0]["match"] == "meaning" and res[0]["similarity"] > 0.3
    # the same question with no embeddings finds nothing: there is no shared word
    from smem.db import Database

    d2 = Database(":memory:")
    _, k2 = d2.create_tenant("Z")
    plain = TestClient(create_app(Settings(db_path=":memory:", embeddings="none"), d2, RuleExtractor()))
    plain.post("/v1/memories", json={"text": "I live in Pune."}, headers=auth(k2))
    assert plain.post("/v1/search", json={"q": "where does she stay", "mode": "memories"}, headers=auth(k2)).json()["results"] == []


def test_results_found_by_both_keyword_and_meaning_say_so(sem_client, tenant_a):
    _, k = tenant_a
    sem_client.post("/v1/documents", json={"title": "Plan", "content": "The tax filing deadline is in March."}, headers=auth(k))
    res = sem_client.post("/v1/search", json={"q": "tax deadline", "mode": "documents"}, headers=auth(k)).json()["results"]
    assert res[0]["match"] == "both"


def test_unrelated_text_is_not_returned_just_because_it_is_the_nearest(sem_client, tenant_a):
    _, k = tenant_a
    sem_client.post("/v1/memories", json={"text": "I love chai."}, headers=auth(k))
    res = sem_client.post("/v1/search", json={"q": "tax filing deadline", "mode": "memories"}, headers=auth(k)).json()["results"]
    assert res == []


def test_vectors_never_cross_tenants_or_namespaces(sem_client, tenant_a, tenant_b):
    (_, ka), (_, kb) = tenant_a, tenant_b
    sem_client.post("/v1/memories", json={"namespace": "x", "text": "I live in Pune."}, headers=auth(ka))
    for key, ns in ((kb, "x"), (ka, "y")):
        assert sem_client.post("/v1/search", json={"q": "where does she stay", "namespace": ns}, headers=auth(key)).json()["results"] == []


def test_a_forgotten_or_replaced_fact_is_not_found_by_meaning(sem_client, tenant_a):
    _, k = tenant_a
    sem_client.post("/v1/memories", json={"text": "I live in Mumbai."}, headers=auth(k))
    sem_client.post("/v1/memories", json={"text": "I moved to Pune."}, headers=auth(k))
    texts = [r["text"] for r in sem_client.post("/v1/search", json={"q": "where does she stay", "mode": "memories"}, headers=auth(k)).json()["results"]]
    assert texts == ["Lives in Pune."]


def test_embedder_failure_falls_back_to_keywords_and_reindex_repairs_it(db, settings, tenant_a):
    tid, k = tenant_a
    svc = MemoryService(db, RuleExtractor(), settings, embedder=BrokenEmbedder())
    out = svc.add_document(tid, "default", "Doc", "Pune is a city in India with many cafes.")
    assert out["embedded"] == 0
    assert svc.search(tid, "default", "Pune cafes", "documents")[0]["match"] == "keyword"
    good = MemoryService(db, RuleExtractor(), settings, embedder=ConceptEmbedder())
    assert good.reindex(tid)["embedded"] == 1
    assert good.search(tid, "default", "city home", "documents")[0]["match"] in ("meaning", "both")
    assert good.reindex(tid)["embedded"] == 0  # nothing left to do


def test_changing_the_model_means_old_vectors_are_ignored_until_reindexed(db, settings, tenant_a):
    tid, _ = tenant_a
    a = MemoryService(db, RuleExtractor(), settings, embedder=ConceptEmbedder())
    a.add_memory_text(tid, "default", "I live in Pune.")
    b = MemoryService(db, RuleExtractor(), settings, embedder=HashEmbedder())
    assert b._vector_ranked("memories", tid, "default", b._embed(["stay"])[0]) == []
    assert b.reindex(tid)["embedded"] == 1


def test_reindex_endpoint_and_health_report_the_model(db, settings, tenant_a):
    _, k = tenant_a
    c = TestClient(create_app(settings, db, RuleExtractor(), None))
    assert c.get("/health").json()["embeddings"] == "off"
    assert c.post("/v1/reindex", headers=auth(k)).json()["embedded"] == 0
    c2 = TestClient(create_app(settings, db, RuleExtractor(), ConceptEmbedder()))
    assert c2.get("/health").json()["embeddings"] == "concept:test"


def test_old_databases_get_the_new_columns(tmp_path):
    import sqlite3

    from smem.db import Database

    path = str(tmp_path / "old.db")
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE chunks (id INTEGER PRIMARY KEY, tenant_id INT, namespace TEXT, document_id INT, position INT, text TEXT);"
                      "CREATE TABLE memories (id INTEGER PRIMARY KEY, tenant_id INT, namespace TEXT, subject TEXT, attribute TEXT, value TEXT, text TEXT, kind TEXT, status TEXT, confidence REAL, source_doc_id INT, supersedes_id INT, created_at REAL, last_seen_at REAL);")
    con.close()
    d = Database(path)
    for table in ("chunks", "memories"):
        cols = {r["name"] for r in d.query(f"PRAGMA table_info({table})")}
        assert {"embedding", "embed_model"} <= cols
    d.close()


# ---- the embedding services -------------------------------------------------------------------
def _emb_client(vectors, seen=None, status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if seen is not None:
            seen.update(url=str(request.url), auth=request.headers.get("authorization"), body=body)
        if status != 200:
            return httpx.Response(status, json={"error": "x"})
        data = [{"index": i, "embedding": v} for i, v in enumerate(vectors(body["input"]))]
        return httpx.Response(200, json={"data": data[::-1]})  # out of order on purpose

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_api_embedder_sends_the_right_request_orders_results_and_normalises():
    seen: dict = {}
    ex = OpenAICompatEmbedder("k", "https://generativelanguage.googleapis.com/v1beta/openai/", "emb-1",
                              client=_emb_client(lambda inp: [[3.0, 0.0] if "a" in t else [0.0, 4.0] for t in inp], seen))
    out = ex.embed(["a", "b"])
    assert seen["url"].endswith("/v1beta/openai/embeddings") and seen["auth"] == "Bearer k" and seen["body"]["model"] == "emb-1"
    assert np.allclose(out, [[1, 0], [0, 1]])


@pytest.mark.parametrize("status", [401, 500])
def test_api_embedder_raises_a_clear_error_on_failure(status):
    ex = OpenAICompatEmbedder("k", "https://x.test/v1", "m", client=_emb_client(lambda i: [], None, status))
    with pytest.raises(EmbeddingError):
        ex.embed(["a"])


def test_api_embedder_rejects_a_wrong_vector_count():
    ex = OpenAICompatEmbedder("k", "https://x.test/v1", "m", client=_emb_client(lambda inp: [[1.0, 0.0]]))
    with pytest.raises(EmbeddingError, match="wrong number"):
        ex.embed(["a", "b"])


@pytest.mark.parametrize("kwargs,words", [
    ({"embeddings": "api"}, "SMEM_EMBED_PROVIDER"),
    ({"embeddings": "api", "embed_provider": "gemini"}, "SMEM_EMBED_API_KEY"),
    ({"embeddings": "api", "embed_provider": "gemini", "embed_api_key": "k"}, "SMEM_EMBED_MODEL"),
    ({"embeddings": "banana"}, "must be auto, local, api or none"),
])
def test_embedding_configuration_errors_are_loud(kwargs, words):
    with pytest.raises(ValueError, match=words):
        build_embedder(Settings(**kwargs))


def test_embedder_choice():
    assert build_embedder(Settings(embeddings="none")) is None
    assert isinstance(build_embedder(Settings(embeddings="local")), FastEmbedEmbedder)
    e = build_embedder(Settings(embeddings="api", embed_provider="gemini", embed_api_key="k", embed_model="m"))
    assert e.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"


def test_local_model_for_real_only_when_asked():
    import os

    if not os.environ.get("SMEM_TEST_REAL_EMBED"):
        pytest.skip("set SMEM_TEST_REAL_EMBED=1 to download and run the real local model")
    ex = FastEmbedEmbedder()
    v = ex.embed(["She lives in Pune", "Where does the user stay?", "Quarterly tax filing deadline"])
    assert v[0] @ v[1] > v[0] @ v[2] + 0.05


def test_a_weak_memory_never_outranks_a_strong_document_in_hybrid_search(sem_client, tenant_a):
    """Regression: each list used to be rescaled so its best item scored 1.0, however weak it was."""
    _, k = tenant_a
    sem_client.post("/v1/memories", json={"text": "I love chai."}, headers=auth(k))                 # a drink: weakly related
    sem_client.post("/v1/documents", json={"title": "Tax", "content": "The tax filing deadline is in March."}, headers=auth(k))
    res = sem_client.post("/v1/search", json={"q": "tax filing deadline"}, headers=auth(k)).json()["results"]
    assert res[0]["type"] == "chunk" and res[0]["score"] > 0.8
    assert all(r["type"] != "memory" for r in res)  # the chai fact is below the similarity cut-off and shares no word
