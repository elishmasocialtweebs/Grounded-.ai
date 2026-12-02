"""Sign-in for the hosted MCP server (OAuth 2.1), so ChatGPT and Claude.ai can connect without anyone pasting a key into a chat.

How it works
  1. The chat app finds the server's sign-in address, registers itself (dynamic client registration), and sends the user's
     browser to /authorize.
  2. We show a page (/oauth/consent) naming the app and where it will return to. The user pastes their smem customer key to
     approve. The key never goes to the chat app.
  3. The browser returns to the app with a one-time code. The app swaps it for an access token (1 hour) and a refresh
     token (30 days), both rotated on use.

Security choices
  * Codes, tokens and pending requests are stored only as SHA-256 hashes, so a stolen database file does not hold usable tokens.
  * The library enforces PKCE (S256) and exact redirect addresses; we also accept only https or loopback addresses.
  * A code works once. Using it twice revokes everything issued from it.
  * Tokens are bound to this server's address (RFC 8707); a token meant for another service is refused.
  * Consent page: single-use request id, a cookie-bound anti-forgery token, no framing, no caching, at most 5 key attempts.
  * Revoking or deleting a customer removes their tokens.
"""

from __future__ import annotations

import hashlib
import html
import json
import secrets
import time
from urllib.parse import urlparse

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    AuthorizeError,
    RefreshToken,
    RegistrationError,
    TokenError,
    construct_redirect_uri,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from .db import Database, hash_key, now

SCOPE = "memory"
ACCESS_TTL = 3600
REFRESH_TTL = 30 * 24 * 3600
CODE_TTL = 300
PENDING_TTL = 600
MAX_ATTEMPTS = 5
MAX_CLIENTS = 10_000
MAX_REDIRECTS = 10
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


def _h(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _redirect_ok(uri: str) -> bool:
    """Only https addresses, or http on this same computer (for desktop apps). No fragments, no embedded passwords."""
    u = urlparse(uri)
    if u.fragment or not u.hostname or u.username or u.password:
        return False
    return u.scheme == "https" or (u.scheme == "http" and u.hostname in LOOPBACK)


class SmemOAuthProvider:
    """Plugs into the MCP library's OAuth endpoints (/authorize, /token, /register, /revoke) and stores everything in smem.db."""

    def __init__(self, db: Database, public_url: str):
        self.db = db
        self.public_url = public_url.rstrip("/")
        self.resource = f"{self.public_url}/mcp"

    # ---- housekeeping ----------------------------------------------------------------------------
    def _prune(self) -> None:
        t = now()
        with self.db.tx() as c:
            c.execute("DELETE FROM oauth_pending WHERE expires_at < ?", (t,))
            c.execute("DELETE FROM oauth_codes WHERE expires_at < ?", (t,))
            c.execute("DELETE FROM oauth_tokens WHERE expires_at < ?", (t,))

    def _revoke_grant(self, grant_id: str) -> None:
        with self.db.tx() as c:
            c.execute("DELETE FROM oauth_tokens WHERE grant_id = ?", (grant_id,))

    # ---- clients ---------------------------------------------------------------------------------------
    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        rows = self.db.query("SELECT info FROM oauth_clients WHERE client_id = ?", (client_id,))
        return OAuthClientInformationFull.model_validate_json(rows[0]["info"]) if rows else None

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        uris = [str(u) for u in (client_info.redirect_uris or [])]
        if not uris or len(uris) > MAX_REDIRECTS or not all(_redirect_ok(u) for u in uris):
            raise RegistrationError("invalid_redirect_uri", "redirect addresses must be https (or http on localhost), with no fragment")
        if len(client_info.client_name or "") > 100:
            raise RegistrationError("invalid_client_metadata", "client_name is too long")
        if not client_info.client_id:
            raise RegistrationError("invalid_client_metadata", "no client id")
        if client_info.scope and set(client_info.scope.split()) - {SCOPE}:
            raise RegistrationError("invalid_client_metadata", f"only the '{SCOPE}' scope exists")
        if self.db.query("SELECT count(*) AS n FROM oauth_clients")[0]["n"] >= MAX_CLIENTS:
            raise RegistrationError("invalid_client_metadata", "too many registered apps; try again later")
        with self.db.tx() as c:
            c.execute("INSERT OR REPLACE INTO oauth_clients(client_id, info, created_at) VALUES (?, ?, ?)",
                      (client_info.client_id, client_info.model_dump_json(), now()))

    # ---- step 1: the app sends the browser here -------------------------------------------------------------
    async def authorize(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        if params.resource and params.resource.rstrip("/") != self.resource:
            raise AuthorizeError("invalid_target", "this token is for a different server")
        self._prune()
        req_id = secrets.token_urlsafe(32)
        data = {"state": params.state, "scopes": params.scopes or [SCOPE], "code_challenge": params.code_challenge,
                "redirect_uri": str(params.redirect_uri), "explicit": params.redirect_uri_provided_explicitly}
        with self.db.tx() as c:
            c.execute("INSERT INTO oauth_pending(id_hash, client_id, params, expires_at) VALUES (?, ?, ?, ?)",
                      (_h(req_id), client.client_id, json.dumps(data), now() + PENDING_TTL))
        return f"{self.public_url}/oauth/consent?req={req_id}"

    def pending(self, req_id: str) -> dict | None:
        rows = self.db.query("SELECT * FROM oauth_pending WHERE id_hash = ? AND expires_at >= ?", (_h(req_id), now()))
        return dict(rows[0]) if rows else None

    def set_csrf(self, req_id: str, csrf: str) -> None:
        with self.db.tx() as c:
            c.execute("UPDATE oauth_pending SET csrf_hash = ? WHERE id_hash = ?", (_h(csrf), _h(req_id)))

    def bump_attempts(self, req_id: str) -> int:
        with self.db.tx() as c:
            c.execute("UPDATE oauth_pending SET attempts = attempts + 1 WHERE id_hash = ?", (_h(req_id),))
        rows = self.db.query("SELECT attempts FROM oauth_pending WHERE id_hash = ?", (_h(req_id),))
        return int(rows[0]["attempts"]) if rows else MAX_ATTEMPTS

    def drop_pending(self, req_id: str) -> None:
        with self.db.tx() as c:
            c.execute("DELETE FROM oauth_pending WHERE id_hash = ?", (_h(req_id),))

    # ---- step 2: the user approved; hand the app a one-time code ------------------------------------------------
    def approve(self, req_id: str, tenant_id: int) -> str:
        """Consume the pending request and return the address to send the browser back to (with the code)."""
        p = self.pending(req_id)
        if p is None:
            raise ValueError("this sign-in request has expired")
        data = json.loads(p["params"])
        code = secrets.token_urlsafe(32)
        record = {**data, "resource": self.resource}
        with self.db.tx() as c:
            c.execute("DELETE FROM oauth_pending WHERE id_hash = ?", (_h(req_id),))
            c.execute("INSERT INTO oauth_codes(code_hash, tenant_id, client_id, data, expires_at) VALUES (?, ?, ?, ?, ?)",
                      (_h(code), tenant_id, p["client_id"], json.dumps(record), now() + CODE_TTL))
        return construct_redirect_uri(data["redirect_uri"], code=code, state=data["state"])

    def deny(self, req_id: str) -> str | None:
        p = self.pending(req_id)
        if p is None:
            return None
        data = json.loads(p["params"])
        self.drop_pending(req_id)
        return construct_redirect_uri(data["redirect_uri"], error="access_denied", error_description="The user declined", state=data["state"])

    # ---- step 3: the app swaps the code for tokens -------------------------------------------------------------
    async def load_authorization_code(self, client: OAuthClientInformationFull, authorization_code: str) -> AuthorizationCode | None:
        rows = self.db.query("SELECT * FROM oauth_codes WHERE code_hash = ? AND client_id = ?", (_h(authorization_code), client.client_id))
        if not rows:
            return None
        r = rows[0]
        if r["used"]:  # a code used twice means it was stolen or replayed: cancel everything issued from it
            self._revoke_grant(r["code_hash"])
            return None
        if r["expires_at"] < now():
            return None
        d = json.loads(r["data"])
        return AuthorizationCode(code=authorization_code, scopes=d["scopes"], expires_at=r["expires_at"], client_id=r["client_id"],
                                 code_challenge=d["code_challenge"], redirect_uri=d["redirect_uri"],
                                 redirect_uri_provided_explicitly=d["explicit"], resource=d.get("resource"), subject=str(r["tenant_id"]))

    def _issue(self, tenant_id: int, client_id: str, scopes: list[str], grant_id: str) -> OAuthToken:
        access, refresh = "smo_" + secrets.token_urlsafe(32), "smr_" + secrets.token_urlsafe(32)
        t, sc = now(), " ".join(scopes)
        with self.db.tx() as c:
            c.execute("INSERT INTO oauth_tokens VALUES (?, 'access', ?, ?, ?, ?, ?, ?, ?)", (_h(access), tenant_id, client_id, sc, self.resource, grant_id, t + ACCESS_TTL, t))
            c.execute("INSERT INTO oauth_tokens VALUES (?, 'refresh', ?, ?, ?, ?, ?, ?, ?)", (_h(refresh), tenant_id, client_id, sc, self.resource, grant_id, t + REFRESH_TTL, t))
        return OAuthToken(access_token=access, token_type="Bearer", expires_in=ACCESS_TTL, scope=sc, refresh_token=refresh)

    async def exchange_authorization_code(self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode) -> OAuthToken:
        code_hash = _h(authorization_code.code)
        with self.db.tx() as c:  # claim the code atomically: only one request can win
            n = c.execute("UPDATE oauth_codes SET used = 1 WHERE code_hash = ? AND used = 0", (code_hash,)).rowcount
        if n != 1:
            self._revoke_grant(code_hash)
            raise TokenError("invalid_grant", "this code was already used")
        return self._issue(int(authorization_code.subject), client.client_id, authorization_code.scopes, code_hash)

    async def load_refresh_token(self, client: OAuthClientInformationFull, refresh_token: str) -> RefreshToken | None:
        rows = self.db.query("SELECT * FROM oauth_tokens WHERE token_hash = ? AND kind = 'refresh' AND client_id = ? AND expires_at >= ?",
                             (_h(refresh_token), client.client_id, now()))
        if not rows:
            return None
        r = rows[0]
        return RefreshToken(token=refresh_token, client_id=r["client_id"], scopes=r["scopes"].split(), expires_at=int(r["expires_at"]),
                            resource=r["resource"], subject=str(r["tenant_id"]))

    async def exchange_refresh_token(self, client: OAuthClientInformationFull, refresh_token: RefreshToken, scopes: list[str]) -> OAuthToken:
        old = self.db.query("SELECT grant_id FROM oauth_tokens WHERE token_hash = ?", (_h(refresh_token.token),))
        if not old:
            raise TokenError("invalid_grant", "this refresh token is no longer valid")
        if scopes and not set(scopes) <= set(refresh_token.scopes):
            raise TokenError("invalid_scope", "cannot widen the scope")
        grant = old[0]["grant_id"]
        with self.db.tx() as c:  # rotate: the old pair stops working the moment the new one exists
            n = c.execute("DELETE FROM oauth_tokens WHERE token_hash = ?", (_h(refresh_token.token),)).rowcount
            if n != 1:
                raise TokenError("invalid_grant", "this refresh token was already used")
            c.execute("DELETE FROM oauth_tokens WHERE grant_id = ? AND kind = 'access'", (grant,))
        return self._issue(int(refresh_token.subject), client.client_id, scopes or refresh_token.scopes, grant)

    # ---- using and ending tokens ------------------------------------------------------------------------------------
    async def load_access_token(self, token: str) -> AccessToken | None:
        if token.startswith("sm_"):  # a plain customer key still works (scripts, tests, other clients)
            tid = self.db.tenant_for_key(token.strip())
            if tid is None:
                return None
            return AccessToken(token=hash_key(token), client_id="api-key", scopes=[SCOPE], expires_at=None, resource=self.resource, subject=str(tid))
        rows = self.db.query("SELECT * FROM oauth_tokens WHERE token_hash = ? AND kind = 'access' AND expires_at >= ?", (_h(token), now()))
        if not rows:
            return None
        r = rows[0]
        return AccessToken(token=_h(token), client_id=r["client_id"], scopes=r["scopes"].split(), expires_at=int(r["expires_at"]),
                           resource=r["resource"], subject=str(r["tenant_id"]))

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        rows = self.db.query("SELECT grant_id FROM oauth_tokens WHERE token_hash IN (?, ?)", (_h(token.token), token.token))
        for r in rows:
            self._revoke_grant(r["grant_id"])

    async def exchange_identity_assertion(self, client, params):  # noqa: ANN001
        raise TokenError("unsupported_grant_type", "not supported")


# ---- the consent page ------------------------------------------------------------------------------------------------
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>Connect to your memory</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:30rem;margin:12vh auto;padding:0 1rem;color:#111}}
.box{{border:1px solid #ddd;border-radius:12px;padding:1.5rem}}input[type=password]{{width:100%;box-sizing:border-box;padding:.6rem;margin:.4rem 0 1rem;font-size:1rem}}
button{{padding:.6rem 1.1rem;font-size:1rem;border-radius:8px;border:1px solid #111;cursor:pointer}}.go{{background:#111;color:#fff}}
.err{{color:#b00020}}small{{color:#555}}code{{background:#f3f3f3;padding:0 .25rem}}</style></head><body><div class="box">{body}</div></body></html>"""


def _page(body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(PAGE.format(body=body), status_code=status, headers={
        "Cache-Control": "no-store", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"})


def _form(req_id: str, csrf: str, client_name: str, host: str, error: str = "") -> str:
    e = html.escape
    err = f'<p class="err">{e(error)}</p>' if error else ""
    return (f"<h2>Connect <b>{e(client_name)}</b> to your memory?</h2>"
            f"<p>It will be able to <b>search and read</b> your saved facts and notes, <b>add</b> new ones and <b>forget</b> facts. "
            f"After approval your browser returns to <code>{e(host)}</code>.</p>{err}"
            f'<form method="post" action="/oauth/consent"><input type="hidden" name="req" value="{e(req_id)}">'
            f'<input type="hidden" name="csrf" value="{e(csrf)}">'
            f'<label>Your smem customer key (starts with <code>sm_</code>)<input type="password" name="key" autocomplete="off" autofocus></label>'
            f'<button class="go" name="action" value="approve">Approve</button> <button name="action" value="deny">Cancel</button></form>'
            f"<p><small>Only approve if you started this connection. The key stays on this server and is never given to {e(client_name)}.</small></p>")


def _client_label(provider: SmemOAuthProvider, client_id: str, data: dict) -> tuple[str, str]:
    rows = provider.db.query("SELECT info FROM oauth_clients WHERE client_id = ?", (client_id,))
    name = "an app"
    if rows:
        name = (OAuthClientInformationFull.model_validate_json(rows[0]["info"]).client_name or "an app")[:100]
    return name, urlparse(data["redirect_uri"]).netloc


def consent_router(provider: SmemOAuthProvider) -> APIRouter:
    r = APIRouter()
    secure = provider.public_url.startswith("https://")

    @r.get("/oauth/consent")
    def show(req: str = ""):
        p = provider.pending(req) if 0 < len(req) <= 128 else None
        if p is None:
            return _page("<h2>This sign-in link has expired</h2><p>Go back to the app and start the connection again.</p>", 400)
        csrf = secrets.token_urlsafe(24)
        provider.set_csrf(req, csrf)
        name, host = _client_label(provider, p["client_id"], json.loads(p["params"]))
        resp = _page(_form(req, csrf, name, host))
        resp.set_cookie("smem_csrf", csrf, max_age=PENDING_TTL, httponly=True, samesite="strict", secure=secure, path="/oauth")
        return resp

    @r.post("/oauth/consent")
    def decide(request: Request, req: str = Form(""), csrf: str = Form(""), key: str = Form(""), action: str = Form("")):
        p = provider.pending(req) if 0 < len(req) <= 128 else None
        if p is None:
            return _page("<h2>This sign-in link has expired</h2><p>Go back to the app and start the connection again.</p>", 400)
        cookie = request.cookies.get("smem_csrf", "")
        if not csrf or not cookie or not secrets.compare_digest(csrf, cookie) or not p["csrf_hash"] or not secrets.compare_digest(_h(csrf), p["csrf_hash"]):
            return _page("<h2>Could not verify this request</h2><p>Open the sign-in link again from the app.</p>", 403)
        if action == "deny":
            back = provider.deny(req)
            return RedirectResponse(back, status_code=303) if back else _page("<h2>Cancelled</h2>", 400)
        name, host = _client_label(provider, p["client_id"], json.loads(p["params"]))
        tid = provider.db.tenant_for_key(key.strip()) if key.strip() else None
        if tid is None:
            if provider.bump_attempts(req) >= MAX_ATTEMPTS:
                provider.drop_pending(req)
                return _page("<h2>Too many wrong keys</h2><p>Go back to the app and start again.</p>", 403)
            return _page(_form(req, csrf, name, host, "That key was not recognised."), 403)
        back = provider.approve(req, tid)
        resp = RedirectResponse(back, status_code=303)
        resp.delete_cookie("smem_csrf", path="/oauth")
        return resp

    return r
