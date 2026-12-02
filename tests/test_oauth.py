"""OAuth sign-in for the hosted MCP server: the whole flow a chat app performs, plus attempts to break it."""

import asyncio
import base64
import hashlib
import json
import re
import secrets
import time
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from tests.test_mcp_http import with_session
from tests.test_research_tools import hosted  # noqa: F401  (a real server on a free port)

REDIRECT = "https://chat.example.com/callback"


def pkce():
    verifier = secrets.token_urlsafe(48)
    return verifier, base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()


def http(url):
    return httpx.Client(base_url=url, timeout=20, follow_redirects=False)


def register(c, name="Test Chat", redirect=REDIRECT, **extra):
    r = c.post("/register", json={"redirect_uris": [redirect], "client_name": name, "token_endpoint_auth_method": "none",
                                  "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"], **extra})
    return r


def start(c, url, client_id, challenge, state="st8", redirect=REDIRECT, resource=None, scope="memory"):
    q = {"response_type": "code", "client_id": client_id, "redirect_uri": redirect, "code_challenge": challenge, "code_challenge_method": "S256",
         "state": state, "scope": scope, "resource": resource or f"{url}/mcp"}
    return c.get("/authorize", params=q)


def open_consent(c, authorize_response):
    assert authorize_response.status_code in (302, 307), authorize_response.text
    loc = authorize_response.headers["location"]
    req = parse_qs(urlparse(loc).query)["req"][0]
    page = c.get(f"/oauth/consent?req={req}")
    csrf = re.search(r'name="csrf" value="([^"]+)"', page.text).group(1)
    return req, csrf, page


def approve(c, req, csrf, key, action="approve", cookie=True):
    c.cookies.clear()
    if cookie:
        c.cookies.set("smem_csrf", csrf)
    return c.post("/oauth/consent", data={"req": req, "csrf": csrf, "key": key, "action": action})


def code_from(resp):
    assert resp.status_code == 303, (resp.status_code, resp.text[:200])
    q = parse_qs(urlparse(resp.headers["location"]).query)
    return q["code"][0], q.get("state", [None])[0]


def exchange(c, client_id, code, verifier, redirect=REDIRECT):
    return c.post("/token", data={"grant_type": "authorization_code", "code": code, "redirect_uri": redirect, "client_id": client_id, "code_verifier": verifier})


def full_flow(c, url, key, **kw):
    cid = register(c).json()["client_id"]
    v, ch = pkce()
    req, csrf, _ = open_consent(c, start(c, url, cid, ch))
    code, _ = code_from(approve(c, req, csrf, key))
    r = exchange(c, cid, code, v)
    assert r.status_code == 200, r.text
    return cid, r.json(), code, v


def names(url, token):
    return {t.name for t in asyncio.run(with_session(url, token, lambda s: s.list_tools())).tools}


# ---- discovery --------------------------------------------------------------------------------------------
def test_the_server_advertises_a_real_sign_in(hosted):
    c = http(hosted)
    m = c.get("/.well-known/oauth-authorization-server").json()
    assert m["authorization_endpoint"] == f"{hosted}/authorize" and m["token_endpoint"] == f"{hosted}/token"
    assert m["registration_endpoint"] == f"{hosted}/register" and m["revocation_endpoint"] == f"{hosted}/revoke"
    assert m["code_challenge_methods_supported"] == ["S256"] and "authorization_code" in m["grant_types_supported"]
    pr = c.get("/.well-known/oauth-protected-resource/mcp").json()
    assert pr["resource"] == f"{hosted}/mcp" and pr["authorization_servers"][0].rstrip("/") == hosted


def test_an_unauthenticated_call_is_told_where_to_sign_in(hosted):
    r = http(hosted).post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                          headers={"Accept": "application/json, text/event-stream"})
    assert r.status_code == 401 and "resource_metadata" in r.headers["www-authenticate"]


# ---- the whole flow ------------------------------------------------------------------------------------------
def test_the_full_sign_in_gives_a_token_that_works_and_shows_only_that_customers_data(hosted, tenant_a, tenant_b):
    (_, ka), (_, kb) = tenant_a, tenant_b
    httpx.post(f"{hosted}/v1/documents", json={"title": "Secret A", "content": "Codename Falcon belongs to customer A."}, headers={"Authorization": f"Bearer {ka}"})
    c = http(hosted)
    _, tok, *_ = full_flow(c, hosted, ka)
    assert tok["token_type"] == "Bearer" and tok["access_token"].startswith("smo_") and tok["refresh_token"].startswith("smr_") and tok["expires_in"] == 3600
    assert {"search", "fetch", "remember"} <= names(hosted, tok["access_token"])
    found = asyncio.run(with_session(hosted, tok["access_token"], lambda s: s.call_tool("search", {"query": "Falcon"}))).structured_content["results"]
    assert [x["title"] for x in found] == ["Secret A"]
    _, tok_b, *_ = full_flow(http(hosted), hosted, kb)
    assert asyncio.run(with_session(hosted, tok_b["access_token"], lambda s: s.call_tool("search", {"query": "Falcon"}))).structured_content == {"results": []}


def test_the_state_value_comes_back_unchanged(hosted, tenant_a):
    c = http(hosted)
    cid = register(c).json()["client_id"]
    _, ch = pkce()
    req, csrf, _ = open_consent(c, start(c, hosted, cid, ch, state="abc 123&x=y"))
    assert code_from(approve(c, req, csrf, tenant_a[1]))[1] == "abc 123&x=y"


def test_the_consent_page_names_the_app_and_where_it_returns_and_is_locked_down(hosted):
    c = http(hosted)
    cid = register(c, name="My ChatBot").json()["client_id"]
    _, ch = pkce()
    _, _, page = open_consent(c, start(c, hosted, cid, ch))
    assert "My ChatBot" in page.text and "chat.example.com" in page.text and 'type="password"' in page.text
    h = page.headers
    assert h["x-frame-options"] == "DENY" and "frame-ancestors 'none'" in h["content-security-policy"] and h["cache-control"] == "no-store"
    assert "httponly" in h["set-cookie"].lower() and "samesite=strict" in h["set-cookie"].lower()


def test_an_app_name_cannot_inject_html_into_the_consent_page(hosted):
    c = http(hosted)
    cid = register(c, name='<script>alert(1)</script><img src=x onerror=1>').json()["client_id"]
    _, ch = pkce()
    _, _, page = open_consent(c, start(c, hosted, cid, ch))
    assert "<script>alert" not in page.text and "&lt;script&gt;" in page.text


# ---- what must be refused ----------------------------------------------------------------------------------------
def test_a_wrong_key_is_refused_and_five_wrong_keys_cancel_the_request(hosted, tenant_a):
    c = http(hosted)
    cid = register(c).json()["client_id"]
    _, ch = pkce()
    req, csrf, _ = open_consent(c, start(c, hosted, cid, ch))
    for _ in range(4):
        r = approve(c, req, csrf, "sm_wrong")
        assert r.status_code == 403 and "location" not in r.headers
    assert approve(c, req, csrf, "sm_wrong").status_code == 403
    assert approve(c, req, csrf, tenant_a[1]).status_code == 400  # even the right key: this request is dead


def test_cancel_sends_the_app_back_with_access_denied_and_issues_nothing(hosted, db, tenant_a):
    c = http(hosted)
    cid = register(c).json()["client_id"]
    _, ch = pkce()
    req, csrf, _ = open_consent(c, start(c, hosted, cid, ch, state="zz"))
    r = approve(c, req, csrf, "", action="deny")
    q = parse_qs(urlparse(r.headers["location"]).query)
    assert r.status_code == 303 and q["error"] == ["access_denied"] and q["state"] == ["zz"] and "code" not in q
    assert db.query("SELECT count(*) n FROM oauth_codes")[0]["n"] == 0


def test_a_forged_or_missing_anti_forgery_token_is_refused(hosted, tenant_a):
    c = http(hosted)
    cid = register(c).json()["client_id"]
    _, ch = pkce()
    req, csrf, _ = open_consent(c, start(c, hosted, cid, ch))
    assert approve(c, req, csrf, tenant_a[1], cookie=False).status_code == 403             # no cookie: a cross-site post
    assert approve(c, req, "forged", tenant_a[1]).status_code == 403                      # form value does not match
    c.cookies.clear(); c.cookies.set("smem_csrf", "other")
    assert c.post("/oauth/consent", data={"req": req, "csrf": "other", "key": tenant_a[1], "action": "approve"}).status_code == 403  # matches cookie, not the server's record
    assert approve(c, req, csrf, tenant_a[1]).status_code == 303                          # the real thing still works afterwards


def test_an_expired_or_unknown_request_is_refused(hosted, db, tenant_a):
    c = http(hosted)
    assert c.get("/oauth/consent?req=nope").status_code == 400 and c.get("/oauth/consent").status_code == 400
    assert c.post("/oauth/consent", data={"req": "nope", "csrf": "x", "key": tenant_a[1], "action": "approve"}).status_code == 400
    cid = register(c).json()["client_id"]
    _, ch = pkce()
    req, csrf, _ = open_consent(c, start(c, hosted, cid, ch))
    db._conn.execute("UPDATE oauth_pending SET expires_at = 1"); db._conn.commit()
    assert approve(c, req, csrf, tenant_a[1]).status_code == 400


def test_a_code_works_once_and_reusing_it_cancels_the_tokens_it_made(hosted, tenant_a):
    c = http(hosted)
    cid, tok, code, v = full_flow(c, hosted, tenant_a[1])
    assert names(hosted, tok["access_token"])
    again = exchange(c, cid, code, v)
    assert again.status_code == 400 and again.json()["error"] == "invalid_grant"
    with pytest.raises(Exception):
        names(hosted, tok["access_token"])                                                  # the first token was cancelled
    assert c.post("/token", data={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"], "client_id": cid}).status_code == 400


def test_the_wrong_pkce_verifier_is_refused_and_the_code_is_not_spent_by_a_forger(hosted, tenant_a):
    c = http(hosted)
    cid = register(c).json()["client_id"]
    v, ch = pkce()
    req, csrf, _ = open_consent(c, start(c, hosted, cid, ch))
    code, _ = code_from(approve(c, req, csrf, tenant_a[1]))
    bad = exchange(c, cid, code, "x" * 50)
    assert bad.status_code == 400 and bad.json()["error"] == "invalid_grant"
    assert exchange(c, cid, code, v).status_code == 200


def test_a_code_cannot_be_used_by_a_different_app(hosted, tenant_a):
    c = http(hosted)
    cid = register(c).json()["client_id"]
    other = register(c, name="Other").json()["client_id"]
    v, ch = pkce()
    req, csrf, _ = open_consent(c, start(c, hosted, cid, ch))
    code, _ = code_from(approve(c, req, csrf, tenant_a[1]))
    assert exchange(c, other, code, v).status_code == 400
    assert exchange(c, cid, code, v).status_code == 200


def test_an_expired_code_is_refused(hosted, db, tenant_a):
    c = http(hosted)
    cid = register(c).json()["client_id"]
    v, ch = pkce()
    req, csrf, _ = open_consent(c, start(c, hosted, cid, ch))
    code, _ = code_from(approve(c, req, csrf, tenant_a[1]))
    db._conn.execute("UPDATE oauth_codes SET expires_at = 1"); db._conn.commit()
    assert exchange(c, cid, code, v).status_code == 400


@pytest.mark.parametrize("bad", ["http://evil.example.com/cb", "javascript:alert(1)", "data:text/html,x", "ftp://x.example.com/cb", "https://u:p@x.example.com/cb",
                                 "https://x.example.com/cb#frag", "myapp://callback"])
def test_unsafe_redirect_addresses_cannot_be_registered(hosted, bad):
    r = register(http(hosted), redirect=bad)
    assert r.status_code == 400, (bad, r.text)


@pytest.mark.parametrize("ok", ["https://chat.example.com/cb", "http://localhost:3000/cb", "http://127.0.0.1:8123/cb"])
def test_https_and_local_redirects_can_be_registered(hosted, ok):
    assert register(http(hosted), redirect=ok).status_code == 201


def test_an_unregistered_redirect_address_gets_an_error_page_and_no_redirect(hosted):
    c = http(hosted)
    cid = register(c).json()["client_id"]
    _, ch = pkce()
    r = start(c, hosted, cid, ch, redirect="https://attacker.example.com/steal")
    assert r.status_code == 400 and "location" not in r.headers


def test_an_authorization_request_for_a_different_server_is_refused(hosted):
    c = http(hosted)
    cid = register(c).json()["client_id"]
    _, ch = pkce()
    r = start(c, hosted, cid, ch, resource="https://some-other-service.example.com/mcp")
    assert "invalid_target" in r.headers.get("location", "") + r.text


def test_only_the_memory_scope_exists(hosted):
    assert register(http(hosted), scope="memory admin").status_code == 400
    c = http(hosted)
    cid = register(c).json()["client_id"]
    _, ch = pkce()
    r = start(c, hosted, cid, ch, scope="admin")
    assert "invalid_scope" in r.headers.get("location", "") + r.text


# ---- refresh, revoke, expiry, storage ---------------------------------------------------------------------------------------
def test_refreshing_gives_new_tokens_and_the_old_ones_stop_working(hosted, tenant_a):
    c = http(hosted)
    cid, tok, *_ = full_flow(c, hosted, tenant_a[1])
    r = c.post("/token", data={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"], "client_id": cid})
    assert r.status_code == 200
    new = r.json()
    assert new["access_token"] != tok["access_token"] and new["refresh_token"] != tok["refresh_token"]
    assert names(hosted, new["access_token"])
    with pytest.raises(Exception):
        names(hosted, tok["access_token"])
    assert c.post("/token", data={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"], "client_id": cid}).status_code == 400  # old refresh is spent


def test_refreshing_cannot_widen_the_scope(hosted, tenant_a):
    c = http(hosted)
    cid, tok, *_ = full_flow(c, hosted, tenant_a[1])
    assert c.post("/token", data={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"], "client_id": cid, "scope": "memory admin"}).status_code == 400


def test_another_apps_refresh_token_cannot_be_used(hosted, tenant_a):
    c = http(hosted)
    _, tok, *_ = full_flow(c, hosted, tenant_a[1])
    other = register(c, name="Other").json()["client_id"]
    assert c.post("/token", data={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"], "client_id": other}).status_code == 400


def test_revoking_ends_both_tokens(hosted, tenant_a):
    c = http(hosted)
    cid, tok, *_ = full_flow(c, hosted, tenant_a[1])
    assert c.post("/revoke", data={"token": tok["access_token"], "client_id": cid, "client_secret": ""}).status_code == 200
    with pytest.raises(Exception):
        names(hosted, tok["access_token"])
    assert c.post("/token", data={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"], "client_id": cid}).status_code == 400


def test_an_expired_access_token_is_refused_but_its_refresh_token_still_works(hosted, db, tenant_a):
    c = http(hosted)
    cid, tok, *_ = full_flow(c, hosted, tenant_a[1])
    db._conn.execute("UPDATE oauth_tokens SET expires_at = 1 WHERE kind = 'access'"); db._conn.commit()
    with pytest.raises(Exception):
        names(hosted, tok["access_token"])
    r = c.post("/token", data={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"], "client_id": cid})
    assert r.status_code == 200 and names(hosted, r.json()["access_token"])


def test_a_token_issued_for_another_server_is_refused(hosted, db, tenant_a):
    c = http(hosted)
    _, tok, *_ = full_flow(c, hosted, tenant_a[1])
    db._conn.execute("UPDATE oauth_tokens SET resource = 'https://other.example.com/mcp'"); db._conn.commit()
    with pytest.raises(Exception):
        names(hosted, tok["access_token"])


def test_tokens_and_codes_are_stored_only_as_hashes(hosted, db, tenant_a):
    c = http(hosted)
    _, tok, code, _ = full_flow(c, hosted, tenant_a[1])
    dump = json.dumps([dict(r) for t in ("oauth_tokens", "oauth_codes", "oauth_pending") for r in db.query(f"SELECT * FROM {t}")])
    for secret in (tok["access_token"], tok["refresh_token"], code, tenant_a[1]):
        assert secret not in dump
    hashes = {r["token_hash"] for r in db.query("SELECT token_hash FROM oauth_tokens")}
    assert hashlib.sha256(tok["access_token"].encode()).hexdigest() in hashes and hashlib.sha256(tok["refresh_token"].encode()).hexdigest() in hashes


def test_deleting_a_customer_removes_their_tokens_and_the_token_stops_working(hosted, db, tenant_a):
    tid, key = tenant_a
    c = http(hosted)
    _, tok, *_ = full_flow(c, hosted, key)
    db.delete_tenant(tid)
    assert db.query("SELECT count(*) n FROM oauth_tokens")[0]["n"] == 0
    with pytest.raises(Exception):
        names(hosted, tok["access_token"])


def test_a_plain_customer_key_still_works_as_a_bearer_token(hosted, tenant_a):
    assert {"search", "fetch"} <= names(hosted, tenant_a[1])
    with pytest.raises(Exception):
        names(hosted, "sm_not_a_real_key")
    with pytest.raises(Exception):
        names(hosted, "smo_not_a_real_token")


def test_two_requests_using_the_same_code_at_the_same_time_get_one_token_at_most(hosted, tenant_a):
    import threading

    c = http(hosted)
    cid = register(c).json()["client_id"]
    v, ch = pkce()
    req, csrf, _ = open_consent(c, start(c, hosted, cid, ch))
    code, _ = code_from(approve(c, req, csrf, tenant_a[1]))
    results = []

    def go():
        results.append(exchange(http(hosted), cid, code, v).status_code)

    ts = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert results.count(200) <= 1 and set(results) <= {200, 400}


def test_registering_apps_is_rate_limited(db):
    from fastapi.testclient import TestClient

    from smem.api import create_app
    from smem.config import Settings
    from smem.extract import RuleExtractor

    app = create_app(Settings(db_path=":memory:", embeddings="none", mcp_http=True, public_url="http://localhost:8000", oauth_register_limit=3), db, RuleExtractor(), None)
    with TestClient(app) as c:
        codes = [register(c, name=f"a{i}").status_code for i in range(5)]
    assert codes == [201, 201, 201, 429, 429]


# ---- the provider on its own: these rules must hold even if the library in front of it changes ------------------
def _provider(db):
    from smem.oauth import SmemOAuthProvider

    return SmemOAuthProvider(db, "http://localhost:8000")


def _issued(db, tid):
    """Run the provider by hand: register an app, approve, and return (provider, client, code object)."""
    from mcp.server.auth.provider import AuthorizationParams
    from mcp.shared.auth import OAuthClientInformationFull

    p = _provider(db)
    client = OAuthClientInformationFull(client_id="c1", redirect_uris=[REDIRECT], token_endpoint_auth_method="none", client_name="x")
    asyncio.run(p.register_client(client))
    url = asyncio.run(p.authorize(client, AuthorizationParams(state="s", scopes=["memory"], code_challenge="c" * 43, redirect_uri=REDIRECT,
                                                              redirect_uri_provided_explicitly=True, resource="http://localhost:8000/mcp")))
    req = parse_qs(urlparse(url).query)["req"][0]
    back = p.approve(req, tid)
    code = parse_qs(urlparse(back).query)["code"][0]
    return p, client, asyncio.run(p.load_authorization_code(client, code))


def test_a_code_object_cannot_be_exchanged_twice_even_if_loaded_twice(db, tenant_a):
    from mcp.server.auth.provider import TokenError

    p, client, code = _issued(db, tenant_a[0])
    asyncio.run(p.exchange_authorization_code(client, code))          # two requests that both loaded the code before either exchanged it
    with pytest.raises(TokenError):
        asyncio.run(p.exchange_authorization_code(client, code))
    assert db.query("SELECT count(*) n FROM oauth_tokens")[0]["n"] == 0  # and the double use cancelled what the first one got


def test_the_provider_itself_rejects_an_expired_access_token(db, tenant_a):
    p, client, code = _issued(db, tenant_a[0])
    tok = asyncio.run(p.exchange_authorization_code(client, code))
    assert asyncio.run(p.load_access_token(tok.access_token)) is not None
    db._conn.execute("UPDATE oauth_tokens SET expires_at = 1"); db._conn.commit()
    assert asyncio.run(p.load_access_token(tok.access_token)) is None
    assert asyncio.run(p.load_refresh_token(client, tok.refresh_token)) is None


def test_the_provider_itself_refuses_to_widen_the_scope_on_refresh(db, tenant_a):
    from mcp.server.auth.provider import TokenError

    p, client, code = _issued(db, tenant_a[0])
    tok = asyncio.run(p.exchange_authorization_code(client, code))
    rt = asyncio.run(p.load_refresh_token(client, tok.refresh_token))
    with pytest.raises(TokenError):
        asyncio.run(p.exchange_refresh_token(client, rt, ["memory", "admin"]))
    assert asyncio.run(p.exchange_refresh_token(client, rt, ["memory"])).access_token


def test_a_refresh_token_works_only_once_even_if_loaded_twice(db, tenant_a):
    from mcp.server.auth.provider import TokenError

    p, client, code = _issued(db, tenant_a[0])
    tok = asyncio.run(p.exchange_authorization_code(client, code))
    rt = asyncio.run(p.load_refresh_token(client, tok.refresh_token))
    asyncio.run(p.exchange_refresh_token(client, rt, []))
    with pytest.raises(TokenError):
        asyncio.run(p.exchange_refresh_token(client, rt, []))
