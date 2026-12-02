"""The hosted (web) MCP server: sign-in, customer separation, limits, and that the rest of the API still works."""

import asyncio
import socket
import threading
import time

import httpx
import httpx2
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver.exceptions import ToolError

from smem.api import create_app
from smem.client import SmemError
from smem.config import Settings
from smem.extract import RuleExtractor
from smem.mcp_http import LocalBackend
from smem.secrets import SecretBox
from smem.service import MemoryService
from smem.sync import ConnectionService

HDR = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(app, port):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            return server, thread
        time.sleep(0.05)
    raise RuntimeError("server did not start")


@pytest.fixture()
def hosted(db):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    settings = Settings(db_path=":memory:", embeddings="none", admin_key="admin-secret", mcp_http=True, public_url=url)
    server, thread = start(create_app(settings, db, RuleExtractor(), None), port)
    yield url
    server.should_exit = True
    thread.join(5)


async def with_session(url, key, fn):
    http = httpx2.AsyncClient(headers={"Authorization": f"Bearer {key}"}, timeout=30)
    async with streamable_http_client(f"{url}/mcp", http_client=http) as streams:
        async with ClientSession(streams[0], streams[1]) as s:
            await s.initialize()
            return await fn(s)


def tool(url, key, name, args=None):
    async def go(s):
        r = await s.call_tool(name, args or {})
        return r.is_error, (r.content[0].text if r.content else "")

    return asyncio.run(with_session(url, key, go))


# ---- sign-in ----------------------------------------------------------------------------------
def test_no_key_or_a_wrong_key_is_refused_before_any_tool_runs(hosted):
    for headers in ({}, {"Authorization": "Bearer sm_wrong"}, {"Authorization": "Basic abc"}):
        r = httpx.post(f"{hosted}/mcp", json=INIT, headers={**HDR, **headers})
        assert r.status_code == 401, headers
    assert "invalid_token" in httpx.post(f"{hosted}/mcp", json=INIT, headers=HDR).headers["www-authenticate"]


def test_a_valid_key_can_use_the_tools(hosted, tenant_a):
    _, key = tenant_a
    assert asyncio.run(with_session(hosted, key, lambda s: s.list_tools())).tools  # a non-empty tool list
    names = {t.name for t in asyncio.run(with_session(hosted, key, lambda s: s.list_tools())).tools}
    assert names == {"remember", "recall", "get_profile", "save_note", "save_link", "list_memories", "forget", "sync_connection", "search", "fetch"}
    err, text = tool(hosted, key, "remember", {"text": "My name is Priya. I live in Pune."})
    assert not err and '"learned": 2' in text
    err, text = tool(hosted, key, "get_profile")
    assert not err and "Lives in Pune." in text and key not in text


def test_two_customers_are_completely_separate(hosted, tenant_a, tenant_b):
    (_, ka), (_, kb) = tenant_a, tenant_b
    tool(hosted, ka, "remember", {"text": "I live in Pune."})
    tool(hosted, ka, "save_note", {"content": "Secret plan: launch codename Falcon in March."})
    _, prof = tool(hosted, kb, "get_profile")
    assert '"static": []' in prof.replace("\n", "").replace("  ", " ") or "Pune" not in prof
    assert "Pune" not in prof
    _, found = tool(hosted, kb, "recall", {"query": "Falcon launch"})
    assert "Falcon" not in found
    _, mine = tool(hosted, ka, "recall", {"query": "Falcon launch"})
    assert "Falcon" in mine


def test_the_same_customer_through_the_web_mcp_and_the_rest_api_sees_the_same_memory(hosted, tenant_a):
    _, key = tenant_a
    tool(hosted, key, "remember", {"text": "I live in Goa.", "namespace": "shared"})
    r = httpx.get(f"{hosted}/v1/profile", params={"namespace": "shared"}, headers={"Authorization": f"Bearer {key}"})
    assert r.json()["static"] == ["Lives in Goa."]


# ---- what the tools refuse ---------------------------------------------------------------------
def test_tools_apply_the_same_input_checks_as_the_rest_api(hosted, tenant_a):
    _, key = tenant_a
    err, text = tool(hosted, key, "remember", {"text": "I live in Goa.", "namespace": "../etc"})
    assert err and "namespace must be" in text
    err, text = tool(hosted, key, "save_link", {"url": "http://169.254.169.254/latest/meta-data/"})
    assert err and "public website" in text
    err, text = tool(hosted, key, "forget", {"memory_id": 999})
    assert err and "not found" in text
    err, text = tool(hosted, key, "sync_connection", {"connection_id": 999})
    assert err and "not found" in text


def test_a_customer_cannot_forget_or_sync_another_customers_things(hosted, tenant_a, tenant_b):
    (_, ka), (_, kb) = tenant_a, tenant_b
    tool(hosted, ka, "remember", {"text": "I live in Pune."})
    _, listing = tool(hosted, ka, "list_memories")
    mid = int(listing.split('"id": ')[1].split(",")[0].split("\n")[0])
    err, text = tool(hosted, kb, "forget", {"memory_id": mid})
    assert err and "not found" in text
    assert "Pune" in tool(hosted, ka, "get_profile")[1]


# ---- limits and web safety -----------------------------------------------------------------------
def test_an_oversized_request_is_refused(hosted, tenant_a):
    _, key = tenant_a
    big = {**INIT, "params": {**INIT["params"], "padding": "x" * 1_200_000}}
    r = httpx.post(f"{hosted}/mcp", json=big, headers={**HDR, "Authorization": f"Bearer {key}"})
    assert r.status_code in (400, 413)


def test_a_request_for_another_host_name_is_refused(hosted, tenant_a):
    """DNS-rebinding protection: only this server's own host names are accepted."""
    _, key = tenant_a
    r = httpx.post(f"{hosted}/mcp", json=INIT, headers={**HDR, "Authorization": f"Bearer {key}", "Host": "evil.example"})
    assert r.status_code in (400, 403, 421)
    r2 = httpx.post(f"{hosted}/mcp", json=INIT, headers={**HDR, "Authorization": f"Bearer {key}", "Origin": "https://evil.example"})
    assert r2.status_code in (400, 403)


def test_the_rest_api_is_unchanged_when_the_web_mcp_is_on(hosted, tenant_a):
    _, key = tenant_a
    assert httpx.get(f"{hosted}/health").json()["ok"] is True
    assert httpx.get(f"{hosted}/v1/profile", headers={"Authorization": f"Bearer {key}"}).status_code == 200
    assert httpx.get(f"{hosted}/v1/profile").status_code == 401
    assert httpx.get(f"{hosted}/docs").status_code == 200


def test_the_web_mcp_is_off_unless_switched_on(db):
    port = free_port()
    server, thread = start(create_app(Settings(db_path=":memory:", embeddings="none"), db, RuleExtractor(), None), port)
    try:
        assert httpx.post(f"http://127.0.0.1:{port}/mcp", json=INIT, headers=HDR).status_code == 404
    finally:
        server.should_exit = True
        thread.join(5)


# ---- the verifier and the backend, directly ----------------------------------------------------------
def test_a_customer_key_becomes_a_token_that_never_carries_the_key(db, tenant_a):
    from smem.oauth import SmemOAuthProvider

    tid, key = tenant_a
    p = SmemOAuthProvider(db, "http://localhost:8000")
    tok = asyncio.run(p.load_access_token(key))
    assert tok.subject == str(tid) and key not in (tok.token, tok.client_id, tok.subject) and tok.scopes == ["memory"]
    assert tok.resource == "http://localhost:8000/mcp"
    assert asyncio.run(p.load_access_token("sm_nope")) is None and asyncio.run(p.load_access_token("")) is None


def test_the_backend_maps_errors_like_the_client_does(db, settings, tenant_a):
    tid, _ = tenant_a
    svc = MemoryService(db, RuleExtractor(), settings, None)
    be = LocalBackend(tid, svc, ConnectionService(db, svc, SecretBox("")))
    for call, status in ((lambda: be.remember("x", "bad ns!"), 422), (lambda: be.add_document(), 422), (lambda: be.add_document(content="a", url="https://x.test"), 422),
                         (lambda: be.add_document(url="http://127.0.0.1/x"), 422), (lambda: be.forget(5), 404), (lambda: be.sync(5), 404),
                         (lambda: be.search("q", mode="nonsense"), 422)):
        with pytest.raises(SmemError) as e:
            call()
        assert e.value.status == status


def test_a_tool_called_without_any_sign_in_fails_closed(hosted, db, settings):
    """Calling the server object directly (no web request, so no sign-in) must not reach anyone's data."""
    from smem.mcp_http import build_http_mcp

    svc = MemoryService(db, RuleExtractor(), settings, None)
    server, _, _ = build_http_mcp(svc, ConnectionService(db, svc, SecretBox("")), "http://localhost:8000")
    with pytest.raises(ToolError) as e:
        asyncio.run(server.call_tool("get_profile", {}))
    assert "401" in str(e.value)
