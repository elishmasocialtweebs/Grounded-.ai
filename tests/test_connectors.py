"""Connectors: the sync engine, token safety, and the GitHub, Notion and web connectors (all against mocked services)."""

import base64
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from smem import connectors as registry
from smem.api import create_app
from smem.config import Settings
from smem.connectors.base import ConnectorError, FetchResult, Item
from smem.connectors.github import GitHubConnector
from smem.connectors.notion import NotionConnector, block_text
from smem.connectors.web import WebConnector, normalise
from smem.extract import RuleExtractor
from smem.secrets import SecretBox, SecretsDisabled, generate_key
from tests.conftest import auth

KEY = generate_key()


def mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture()
def secret_settings():
    return Settings(db_path=":memory:", anthropic_api_key="", admin_key="admin-secret", embeddings="none", secret_key=KEY)


class FakeConnector:
    """Returns whatever the test sets in `plan`, so the sync engine can be tested on its own."""

    type = "fake"
    needs_secret = False
    help = "test connector"
    plan: dict = {}

    def validate(self, config):
        return dict(config)

    def fetch(self, config, secret, state, client):
        p = FakeConnector.plan
        if p.get("raise"):
            raise ConnectorError(p["raise"])
        items = [Item(i, t, x, f"https://x.test/{i}") for i, t, x in p.get("items", [])]
        return FetchResult(items, set(p.get("seen", [i.external_id for i in items])), p.get("complete", True), {"n": state.get("n", 0) + 1}, [])


@pytest.fixture()
def fake(monkeypatch):
    monkeypatch.setitem(registry.REGISTRY, "fake", FakeConnector())
    FakeConnector.plan = {}
    return FakeConnector


@pytest.fixture()
def cclient(db, secret_settings, fake):
    return TestClient(create_app(secret_settings, db, RuleExtractor(), None))


def make(c, k, **kw):
    body = {"type": "fake", "name": "f", "namespace": "n", **kw}
    return c.post("/v1/connections", json=body, headers=auth(k))


def sync(c, k, cid):
    return c.post(f"/v1/connections/{cid}/sync", headers=auth(k))


def search(c, k, q):
    return c.post("/v1/search", json={"q": q, "namespace": "n"}, headers=auth(k)).json()["results"]


# ---- the sync engine ----------------------------------------------------------------
def test_sync_adds_then_skips_unchanged_then_updates_then_removes(cclient, tenant_a, fake):
    _, k = tenant_a
    cid = make(cclient, k).json()["id"]
    fake.plan = {"items": [("a", "Doc A", "Alpha apples grow here."), ("b", "Doc B", "Banana bread recipe.")]}
    s1 = sync(cclient, k, cid).json()
    assert (s1["added"], s1["updated"], s1["unchanged"], s1["removed"]) == (2, 0, 0, 0)
    assert search(cclient, k, "apples")[0]["title"] == "Doc A"
    s2 = sync(cclient, k, cid).json()
    assert (s2["added"], s2["updated"], s2["unchanged"]) == (0, 0, 2)
    fake.plan = {"items": [("a", "Doc A", "Alpha oranges grow here now.")], "seen": ["a", "b"]}
    s3 = sync(cclient, k, cid).json()
    assert (s3["added"], s3["updated"], s3["unchanged"], s3["removed"]) == (0, 1, 1, 0)
    assert search(cclient, k, "apples") == [] and search(cclient, k, "oranges")[0]["title"] == "Doc A"
    fake.plan = {"items": [], "seen": ["a"]}
    assert sync(cclient, k, cid).json()["removed"] == 1
    assert search(cclient, k, "banana") == []
    assert len(cclient.get("/v1/documents?namespace=n", headers=auth(k)).json()["documents"]) == 1


def test_a_partial_listing_never_removes_documents(cclient, tenant_a, fake):
    _, k = tenant_a
    cid = make(cclient, k).json()["id"]
    fake.plan = {"items": [("a", "A", "alpha"), ("b", "B", "beta")]}
    sync(cclient, k, cid)
    fake.plan = {"items": [], "seen": ["a"], "complete": False}
    s = sync(cclient, k, cid).json()
    assert s["removed"] == 0 and s["complete"] is False
    assert len(cclient.get("/v1/documents?namespace=n", headers=auth(k)).json()["documents"]) == 2


def test_a_failing_service_reports_the_error_and_keeps_the_documents(cclient, tenant_a, fake):
    _, k = tenant_a
    cid = make(cclient, k).json()["id"]
    fake.plan = {"items": [("a", "A", "alpha")]}
    sync(cclient, k, cid)
    fake.plan = {"raise": "the service said no"}
    r = sync(cclient, k, cid)
    assert r.status_code == 502 and "the service said no" in r.json()["detail"]
    conn = cclient.get("/v1/connections", headers=auth(k)).json()["connections"][0]
    assert conn["status"] == "error" and conn["last_error"] == "the service said no"
    assert len(cclient.get("/v1/documents?namespace=n", headers=auth(k)).json()["documents"]) == 1


def test_state_does_not_advance_when_an_item_fails_to_store(cclient, tenant_a, fake, db):
    _, k = tenant_a
    cid = make(cclient, k).json()["id"]
    fake.plan = {"items": [("a", "A", "alpha"), ("blank", "B", "   ")]}  # a blank text cannot be stored
    s = sync(cclient, k, cid).json()
    assert s["added"] == 1 and len(s["errors"]) == 1
    assert db.query("SELECT state FROM connections WHERE id=?", (cid,))[0]["state"] == "{}"
    assert cclient.get("/v1/connections", headers=auth(k)).json()["connections"][0]["status"] == "partial"


def test_only_one_sync_at_a_time_per_connection(db, secret_settings, fake, tenant_a):
    from smem.secrets import SecretBox
    from smem.service import MemoryService
    from smem.sync import Busy, ConnectionService

    tid, _ = tenant_a
    svc = ConnectionService(db, MemoryService(db, RuleExtractor(), secret_settings, None), SecretBox(KEY))
    cid = svc.create(tid, "n", "fake", "f", {})["id"]
    svc._running.add(cid)
    with pytest.raises(Busy):
        svc.sync(tid, cid)


def test_connections_are_private_to_their_tenant(cclient, tenant_a, tenant_b, fake):
    (_, ka), (_, kb) = tenant_a, tenant_b
    cid = make(cclient, ka).json()["id"]
    assert cclient.get("/v1/connections", headers=auth(kb)).json()["connections"] == []
    assert sync(cclient, kb, cid).status_code == 404
    assert cclient.delete(f"/v1/connections/{cid}", headers=auth(kb)).status_code == 404
    assert len(cclient.get("/v1/connections", headers=auth(ka)).json()["connections"]) == 1


def test_deleting_a_connection_removes_what_it_brought_in(cclient, tenant_a, fake):
    _, k = tenant_a
    cid = make(cclient, k).json()["id"]
    fake.plan = {"items": [("a", "A", "alpha apples")]}
    sync(cclient, k, cid)
    out = cclient.delete(f"/v1/connections/{cid}", headers=auth(k)).json()
    assert out["documents_removed"] == 1 and search(cclient, k, "apples") == []
    cid2 = make(cclient, k).json()["id"]
    sync(cclient, k, cid2)
    assert cclient.delete(f"/v1/connections/{cid2}?delete_documents=false", headers=auth(k)).json()["documents_removed"] == 0
    assert search(cclient, k, "apples")  # kept, now an ordinary document


def test_facts_learned_from_connected_documents_are_forgotten_with_them(cclient, tenant_a, fake):
    _, k = tenant_a
    cid = make(cclient, k, extract_facts=True).json()["id"]
    fake.plan = {"items": [("a", "A", "I live in Goa.")]}
    sync(cclient, k, cid)
    assert cclient.get("/v1/profile?namespace=n", headers=auth(k)).json()["static"] == ["Lives in Goa."]
    cclient.delete(f"/v1/connections/{cid}", headers=auth(k))
    assert cclient.get("/v1/profile?namespace=n", headers=auth(k)).json()["static"] == []


# ---- token safety -----------------------------------------------------------------------
def test_tokens_are_encrypted_and_never_returned(cclient, tenant_a, db, fake):
    _, k = tenant_a
    r = make(cclient, k, secret="ghp_supersecrettoken123")
    assert r.status_code == 200 and r.json()["has_secret"] is True
    assert "secret" not in json.dumps(r.json()).replace("has_secret", "") and "ghp_" not in r.text
    assert "ghp_" not in cclient.get("/v1/connections", headers=auth(k)).text
    blob = db.query("SELECT secret_enc FROM connections")[0]["secret_enc"]
    assert b"ghp_supersecrettoken123" not in blob and SecretBox(KEY).decrypt(blob) == "ghp_supersecrettoken123"


def test_a_token_cannot_be_stored_without_an_encryption_key(db, tenant_a, fake):
    _, k = tenant_a
    c = TestClient(create_app(Settings(db_path=":memory:", embeddings="none", secret_key=""), db, RuleExtractor(), None))
    r = make(c, k, secret="tok")
    assert r.status_code == 422 and "SMEM_SECRET_KEY" in r.json()["detail"]
    assert make(c, k).status_code == 200  # a connector that needs no token is fine


def test_a_wrong_encryption_key_is_reported_not_crashed(db, tenant_a, fake, secret_settings):
    _, k = tenant_a
    cid = make(TestClient(create_app(secret_settings, db, RuleExtractor(), None)), k, secret="tok").json()["id"]
    other = TestClient(create_app(Settings(db_path=":memory:", embeddings="none", secret_key=generate_key()), db, RuleExtractor(), None))
    r = sync(other, k, cid)
    assert r.status_code == 502 and "cannot be decrypted" in r.json()["detail"]


def test_a_malformed_encryption_key_stops_startup():
    with pytest.raises(ValueError):
        SecretBox("not-a-valid-fernet-key")
    with pytest.raises(SecretsDisabled):
        SecretBox("").encrypt("x")


def test_unknown_types_and_bad_config_are_rejected_clearly(cclient, tenant_a, fake):
    _, k = tenant_a
    assert cclient.post("/v1/connections", json={"type": "dropbox"}, headers=auth(k)).status_code == 422
    assert cclient.post("/v1/connections", json={"type": "github", "config": {"repo": "bad"}}, headers=auth(k)).status_code == 422
    assert cclient.post("/v1/connections", json={"type": "notion", "config": {}}, headers=auth(k)).status_code == 422  # needs a token
    types = {t["type"] for t in cclient.get("/v1/connections/types", headers=auth(k)).json()["types"]}
    assert {"github", "notion", "web"} <= types


# ---- GitHub --------------------------------------------------------------------------------
def github_handler(calls: list, files: dict, shas: dict, status_for: dict | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if (status_for or {}).get(url.split("?")[0]):
            return httpx.Response(status_for[url.split("?")[0]], headers={"x-ratelimit-remaining": "0"})
        if url.endswith("/repos/o/r"):
            return httpx.Response(200, json={"default_branch": "main"})
        if "/git/trees/main" in url:
            tree = [{"path": p, "type": "blob", "sha": shas[p], "size": len(t)} for p, t in files.items()]
            tree.append({"path": "docs", "type": "tree", "sha": "t"})
            return httpx.Response(200, json={"tree": tree, "truncated": False})
        if "raw.githubusercontent.com/o/r/main/" in url:
            return httpx.Response(200, text=files[url.split("/main/")[1]])
        if "/contents/" in url:
            assert request.headers["authorization"] == "Bearer tok"
            return httpx.Response(200, text=files[url.split("/contents/")[1].split("?")[0]])
        return httpx.Response(404)

    return handler


def test_github_reads_matching_files_and_only_downloads_what_changed():
    files = {"README.md": "# Hello\nAbout the project.", "docs/guide.md": "Guide text.", "src/app.py": "print(1)", "docs/big.md": "x" * 5000, "notes.txt": "Plain notes."}
    shas = {p: f"sha-{p}" for p in files}
    calls: list = []
    gh = GitHubConnector()
    cfg = gh.validate({"repo": "o/r", "max_bytes": 1000})
    r1 = gh.fetch(cfg, None, {}, mock_client(github_handler(calls, files, shas)))
    assert sorted(i.external_id for i in r1.items) == ["README.md", "docs/guide.md", "notes.txt"]  # no .py, and big.md is over the limit
    assert r1.complete and r1.items[0].source == "https://github.com/o/r/blob/main/README.md"
    downloads1 = [c for c in calls if "raw.githubusercontent" in c]
    assert len(downloads1) == 3
    calls.clear()
    r2 = gh.fetch(cfg, None, r1.state, mock_client(github_handler(calls, files, shas)))
    assert r2.items == [] and r2.seen_ids == {"README.md", "docs/guide.md", "notes.txt"}
    assert not [c for c in calls if "raw.githubusercontent" in c]
    calls.clear()
    shas["notes.txt"] = "sha-new"
    files["notes.txt"] = "Edited notes."
    r3 = gh.fetch(cfg, None, r2.state, mock_client(github_handler(calls, files, shas)))
    assert [i.external_id for i in r3.items] == ["notes.txt"] and r3.items[0].text == "Edited notes."


def test_github_paths_filter_and_private_repo_uses_the_token():
    files = {"docs/a.md": "A", "other/b.md": "B"}
    calls: list = []
    gh = GitHubConnector()
    r = gh.fetch(gh.validate({"repo": "o/r", "paths": ["docs"]}), "tok", {}, mock_client(github_handler(calls, files, {p: p for p in files})))
    assert [i.external_id for i in r.items] == ["docs/a.md"]
    assert any("/contents/docs/a.md" in c for c in calls) and not any("raw.githubusercontent" in c for c in calls)


@pytest.mark.parametrize("status,words", [(404, "not found"), (401, "refused the token")])
def test_github_errors_are_readable_and_never_contain_the_token(status, words):
    gh = GitHubConnector()
    handler = github_handler([], {}, {}, {"https://api.github.com/repos/o/r": status})
    with pytest.raises(ConnectorError, match=words) as e:
        gh.fetch(gh.validate({"repo": "o/r"}), "SECRET-TOKEN", {}, mock_client(handler))
    assert "SECRET-TOKEN" not in str(e.value)


def test_github_rate_limit_message_and_config_validation():
    gh = GitHubConnector()
    with pytest.raises(ConnectorError, match="rate limit"):
        gh.fetch(gh.validate({"repo": "o/r"}), None, {}, mock_client(github_handler([], {}, {}, {"https://api.github.com/repos/o/r": 403})))
    for bad in ({"repo": "nope"}, {"repo": "../x/y"}, {"repo": "o/r", "branch": "a b"}, {"repo": "o/r", "max_files": 0}, {"repo": "o/r", "max_bytes": 10}):
        with pytest.raises(ValueError):
            gh.validate(bad)


# ---- Notion ------------------------------------------------------------------------------------
def rt(text):
    return [{"plain_text": text}]


def notion_handler(pages: dict, blocks: dict, calls: list, auth_ok="ntok"):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.headers["authorization"] != f"Bearer {auth_ok}":
            return httpx.Response(401)
        assert request.headers["notion-version"]
        if request.url.path == "/v1/search":
            return httpx.Response(200, json={"results": list(pages.values()), "has_more": False})
        bid = request.url.path.split("/")[3]
        return httpx.Response(200, json={"results": blocks.get(bid, []), "has_more": False})

    return handler


def sample_notion():
    pages = {
        "p1": {"object": "page", "id": "p1", "url": "https://notion.so/p1", "last_edited_time": "2026-01-01", "properties": {"Name": {"type": "title", "title": rt("Roadmap")}}},
        "p2": {"object": "page", "id": "p2", "url": "https://notion.so/p2", "last_edited_time": "2026-01-02", "archived": True, "properties": {}},
    }
    blocks = {"p1": [
        {"id": "b1", "type": "heading_1", "heading_1": {"rich_text": rt("Goals")}},
        {"id": "b2", "type": "to_do", "to_do": {"rich_text": rt("Ship connectors"), "checked": True}},
        {"id": "b3", "type": "toggle", "toggle": {"rich_text": rt("More")}, "has_children": True},
        {"id": "b4", "type": "image", "image": {}},
    ], "b3": [{"id": "c1", "type": "paragraph", "paragraph": {"rich_text": rt("Nested detail")}}]}
    return pages, blocks


def test_notion_reads_pages_blocks_and_nested_blocks_and_skips_archived_pages():
    pages, blocks = sample_notion()
    calls: list = []
    n = NotionConnector()
    r = n.fetch(n.validate({}), "ntok", {}, mock_client(notion_handler(pages, blocks, calls)))
    assert [i.external_id for i in r.items] == ["p1"] and r.seen_ids == {"p1"}
    text = r.items[0].text
    assert text.startswith("Roadmap") and "# Goals" in text and "[x] Ship connectors" in text and "Nested detail" in text
    assert r.items[0].source == "https://notion.so/p1"
    calls.clear()
    r2 = n.fetch(n.validate({}), "ntok", r.state, mock_client(notion_handler(pages, blocks, calls)))
    assert r2.items == [] and r2.seen_ids == {"p1"} and not any("/blocks/" in c for c in calls)  # unchanged: no block reads


def test_notion_bad_token_and_rate_limit(monkeypatch):
    n = NotionConnector()
    with pytest.raises(ConnectorError, match="refused the token") as e:
        n.fetch(n.validate({}), "wrong", {}, mock_client(notion_handler({}, {}, [])))
    assert "wrong" not in str(e.value)
    monkeypatch.setattr("smem.connectors.notion.time.sleep", lambda s: None)
    hits = {"n": 0}

    def flaky(request):
        hits["n"] += 1
        return httpx.Response(429, headers={"retry-after": "0"}) if hits["n"] < 3 else httpx.Response(200, json={"results": [], "has_more": False})

    assert n.fetch(n.validate({}), "t", {}, mock_client(flaky)).items == [] and hits["n"] == 3
    with pytest.raises(ConnectorError, match="rate limit"):
        n.fetch(n.validate({}), "t", {}, mock_client(lambda r: httpx.Response(429, headers={"retry-after": "0"})))
    with pytest.raises(ConnectorError, match="needs an integration token"):
        n.fetch(n.validate({}), None, {}, mock_client(lambda r: httpx.Response(200)))


def test_notion_block_conversion():
    assert block_text({"type": "numbered_list_item", "numbered_list_item": {"rich_text": rt("one")}}) == "1. one"
    assert block_text({"type": "table_row", "table_row": {"cells": [rt("a"), rt("b")]}}) == "a | b"
    assert block_text({"type": "unsupported_thing", "unsupported_thing": {}}) == ""


# ---- web crawler --------------------------------------------------------------------------------------
@pytest.fixture()
def public_test_hosts(monkeypatch):
    import smem.ingest as ing

    real = ing.is_public_host
    monkeypatch.setattr(ing, "is_public_host", lambda h: True if h.endswith(".test") else real(h))


def site(pages: dict, robots: str = ""):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, text=robots) if robots else httpx.Response(404)
        if path in pages:
            body = pages[path]
            if isinstance(body, httpx.Response):
                return body
            return httpx.Response(200, text=body, headers={"content-type": "text/html"})
        return httpx.Response(404)

    return handler


def page(title, body, *links):
    return f"<html><head><title>{title}</title></head><body><p>{body}</p>" + "".join(f'<a href="{l}">x</a>' for l in links) + "</body></html>"


def test_crawler_follows_same_host_links_only_and_respects_depth(public_test_hosts):
    pages = {"/": page("Home", "Welcome home", "/a", "https://other.test/x", "/file.pdf", "#top"),
             "/a": page("A", "Page A text", "/b"), "/b": page("B", "Page B text", "/c"), "/c": page("C", "deep")}
    w = WebConnector()
    r = w.fetch(w.validate({"url": "https://site.test/", "max_depth": 2, "delay": 0}), None, {}, mock_client(site(pages)))
    assert sorted(i.external_id for i in r.items) == ["https://site.test/", "https://site.test/a", "https://site.test/b"]  # /c is depth 3
    assert {i.title for i in r.items} == {"Home", "A", "B"} and r.complete


def test_crawler_obeys_robots_txt_and_the_page_limit(public_test_hosts):
    pages = {"/": page("Home", "h", "/private/x", "/a", "/b"), "/private/x": page("P", "secret"), "/a": page("A", "a"), "/b": page("B", "b")}
    w = WebConnector()
    r = w.fetch(w.validate({"url": "https://site.test/", "delay": 0}), None, {}, mock_client(site(pages, "User-agent: *\nDisallow: /private/")))
    assert "https://site.test/private/x" not in {i.external_id for i in r.items} and any("robots.txt" in n for n in r.notes)
    r2 = w.fetch(w.validate({"url": "https://site.test/", "max_pages": 2, "delay": 0}), None, {}, mock_client(site(pages)))
    assert len(r2.items) == 2 and r2.complete is False  # cut short, so nothing may be deleted because of it


def test_crawler_refuses_private_addresses_even_through_a_redirect(public_test_hosts):
    w = WebConnector()
    with pytest.raises(ValueError):
        w.validate({"url": "http://127.0.0.1/"})
    pages = {"/": page("Home", "h", "/go"), "/go": httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})}
    r = w.fetch(w.validate({"url": "https://site.test/", "delay": 0}), None, {}, mock_client(site(pages)))
    assert [i.title for i in r.items] == ["Home"] and any("not a public website" in n for n in r.notes)


def test_normalise_drops_fragments_and_lowercases_the_host():
    assert normalise("https://SITE.test/a#top") == "https://site.test/a" and normalise("https://site.test") == "https://site.test/"


def test_web_connector_end_to_end_through_the_api(db, secret_settings, tenant_a, public_test_hosts):
    _, k = tenant_a
    pages = {"/": page("Home", "We sell filter coffee in Pune.", "/menu"), "/menu": page("Menu", "Cold brew and espresso.")}
    c = TestClient(create_app(secret_settings, db, RuleExtractor(), None, lambda kind: mock_client(site(pages))))
    cid = c.post("/v1/connections", json={"type": "web", "namespace": "n", "config": {"url": "https://site.test/", "delay": 0}}, headers=auth(k)).json()["id"]
    s = c.post(f"/v1/connections/{cid}/sync", headers=auth(k)).json()
    assert s["added"] == 2 and s["errors"] == []
    assert search(c, k, "espresso")[0]["title"] == "Menu"
    pages["/menu"] = page("Menu", "Cold brew and matcha.")
    s2 = c.post(f"/v1/connections/{cid}/sync", headers=auth(k)).json()
    assert (s2["updated"], s2["unchanged"]) == (1, 1) and search(c, k, "espresso") == [] and search(c, k, "matcha")
