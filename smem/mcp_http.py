"""The hosted (web) MCP server: the same tools as the local one, served over HTTP from the smem server itself.

How a request is handled
  1. The MCP library's sign-in layer reads `Authorization: Bearer <customer key>` and calls ApiKeyVerifier.
  2. A bad or missing key is refused with HTTP 401 before any tool runs.
  3. A good key becomes an access token whose client_id is the tenant id. The tool looks it up and builds a
     LocalBackend for that tenant only, so a tool can never reach another customer's data.

The verifier is a swap-in point: OAuth sign-in (needed by ChatGPT) later replaces ApiKeyVerifier with a verifier that
checks OAuth tokens; the tools and LocalBackend do not change.

Stateless mode is used: no per-visitor session is kept in memory, so requests can be served by any process.
"""

from __future__ import annotations

from urllib.parse import urlparse

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from .client import SmemError
from .connectors import ConnectorError
from .db import Database, hash_key
from .ingest import IngestError
from .mcp_server import build_server
from .service import MemoryService, NotFound
from .sync import Busy, ConnectionService
from .validation import check_namespace

MAX_BODY_BYTES = 1_048_576  # a tool call is small; refuse anything bigger than 1 MB
SEARCH_RESULTS = 10         # results returned by `search`
FETCH_MAX_CHARS = 100_000   # longest text `fetch` returns


class ApiKeyVerifier:
    """Accepts a smem customer key as the bearer token."""

    def __init__(self, db: Database):
        self.db = db

    async def verify_token(self, token: str) -> AccessToken | None:
        tenant_id = self.db.tenant_for_key(token.strip()) if token else None
        if tenant_id is None:
            return None
        # The token field carries a hash, never the key itself, so the key cannot leak through a log or an error.
        return AccessToken(token=hash_key(token), client_id=str(tenant_id), scopes=["memory"], expires_at=None)


class LocalBackend:
    """Does what SmemClient does, but directly on the services, for one tenant. Errors become SmemError, like the client's."""

    def __init__(self, tenant_id: int, service: MemoryService, connections: ConnectionService, namespace: str = "default"):
        self.tenant_id, self.service, self.connections, self.namespace = tenant_id, service, connections, namespace

    def _ns(self, namespace: str | None) -> str:
        try:
            return check_namespace(namespace or self.namespace)
        except ValueError as exc:
            raise SmemError(422, str(exc)) from exc

    @staticmethod
    def _guard(fn, *args, **kw):  # noqa: ANN001
        try:
            return fn(*args, **kw)
        except (ValueError, IngestError) as exc:
            raise SmemError(422, str(exc)) from exc
        except NotFound as exc:
            raise SmemError(404, str(exc)) from exc
        except Busy as exc:
            raise SmemError(409, str(exc)) from exc
        except ConnectorError as exc:
            raise SmemError(502, str(exc)) from exc

    def remember(self, text: str, namespace: str | None = None, subject: str = "user") -> dict:
        return self._guard(self.service.add_memory_text, self.tenant_id, self._ns(namespace), text, subject)

    def search(self, query: str, namespace: str | None = None, mode: str = "hybrid", limit: int = 10) -> list[dict]:
        return self._guard(self.service.search, self.tenant_id, self._ns(namespace), query, mode, limit)

    def profile(self, namespace: str | None = None, subject: str = "user") -> dict:
        return self.service.profile(self.tenant_id, self._ns(namespace), subject)

    def memories(self, namespace: str | None = None, status: str = "active", limit: int = 100) -> list[dict]:
        return self.service.memories.list(self.tenant_id, self._ns(namespace), status, limit)

    def forget(self, memory_id: int, namespace: str | None = None) -> dict:
        if not self.service.memories.forget(self.tenant_id, self._ns(namespace), int(memory_id)):
            raise SmemError(404, "memory not found")
        return {"forgotten": int(memory_id)}

    def add_document(self, content: str | None = None, url: str | None = None, title: str = "Untitled", namespace: str | None = None,
                     extract_facts: bool = False) -> dict:
        ns = self._ns(namespace)
        if bool(content) == bool(url):
            raise SmemError(422, "send either 'content' or 'url'")
        if url:
            return self._guard(self.service.add_url, self.tenant_id, ns, url, title, None, extract_facts)
        return self._guard(self.service.add_document, self.tenant_id, ns, title, content or "", "", "text", None, extract_facts)

    def sync(self, connection_id: int) -> dict:
        return self._guard(self.connections.sync, self.tenant_id, int(connection_id))

    # ---- the two tools ChatGPT's research features expect ---------------------------------------------
    # Ids are "doc:<n>" for a saved document and "memory:<n>" for a remembered fact. Both tools read ONE namespace (self.namespace):
    # ChatGPT cannot choose one, and a customer key may serve several people, so the default is a single, configured space.
    @staticmethod
    def _url_for(kind: str, item_id: int, source: str) -> str:
        """ChatGPT only makes a citation when the url is non-empty. Use the real web address when there is one."""
        return source if source.startswith(("http://", "https://")) else f"smem://{kind}/{item_id}"

    def research_search(self, query: str) -> list[dict]:
        hits = self._guard(self.service.search, self.tenant_id, self._ns(None), query, "hybrid", SEARCH_RESULTS * 3)
        out: list[dict] = []
        seen: set[str] = set()
        for h in hits:  # best first; several passages of one document collapse to one result
            if h["type"] == "chunk":
                key, title, url = f"doc:{h['document_id']}", h.get("title") or "Document", self._url_for("documents", h["document_id"], h.get("source") or "")
            else:
                key, title, url = f"memory:{h['id']}", f"Fact: {h['text'][:80]}", self._url_for("memories", h["id"], "")
            if key not in seen:
                seen.add(key)
                out.append({"id": key, "title": title, "url": url})
            if len(out) >= SEARCH_RESULTS:
                break
        return out

    def research_fetch(self, item_id: str) -> dict:
        kind, _, num = (item_id or "").partition(":")
        if kind not in ("doc", "memory") or not num.isdigit() or len(num) > 12:
            raise SmemError(422, "id must look like 'doc:12' or 'memory:7' (use an id returned by search)")
        ns, n = self._ns(None), int(num)
        if kind == "doc":
            d = self._guard(self.service.get_document, self.tenant_id, ns, n, FETCH_MAX_CHARS)
            meta = {"kind": str(d["kind"]), "namespace": ns}
            if d["truncated"]:
                meta["truncated"] = "true"
            return {"id": item_id, "title": d["title"], "text": d["text"], "url": self._url_for("documents", n, d["source"] or ""), "metadata": meta}
        m = self._guard(self.service.get_memory, self.tenant_id, ns, n)
        return {"id": item_id, "title": f"Fact: {m['text'][:80]}", "text": f"{m['subject']}: {m['text']}",
                "url": self._url_for("memories", n, ""), "metadata": {"kind": str(m["kind"]), "about": str(m["subject"]), "attribute": str(m["attribute"]), "namespace": ns}}


def build_http_mcp(service: MemoryService, connections: ConnectionService, public_url: str, namespace: str = "default"):
    """Return the Starlette app that serves MCP at <public_url>/mcp."""
    public_url = public_url.rstrip("/")
    parsed = urlparse(public_url)
    host = parsed.netloc
    hosts = ["localhost:*", "127.0.0.1:*", "[::1]:*", host]
    origins = ["http://localhost:*", "http://127.0.0.1:*", public_url]

    def backend() -> LocalBackend:
        token = get_access_token()
        if token is None:  # cannot happen behind the sign-in layer; fail closed if it ever does
            raise SmemError(401, "not signed in")
        return LocalBackend(int(token.client_id), service, connections, namespace)

    # validate_token_resource is False because a customer key is not issued "for" a resource. When OAuth tokens replace
    # customer keys this must become True, so a token issued for another service is refused.
    auth = AuthSettings(issuer_url=public_url, resource_server_url=f"{public_url}/mcp", required_scopes=["memory"], validate_token_resource=False)
    server: MCPServer = build_server(backend_factory=backend, research_tools=True, token_verifier=ApiKeyVerifier(service.db), auth=auth)
    app = server.streamable_http_app(
        stateless_http=True,
        json_response=True,
        max_request_body_size=MAX_BODY_BYTES,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts, allowed_origins=origins),
    )
    return server, app
