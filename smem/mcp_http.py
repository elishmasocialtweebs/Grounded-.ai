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


def build_http_mcp(service: MemoryService, connections: ConnectionService, public_url: str):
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
        return LocalBackend(int(token.client_id), service, connections)

    # validate_token_resource is False because a customer key is not issued "for" a resource. When OAuth tokens replace
    # customer keys this must become True, so a token issued for another service is refused.
    auth = AuthSettings(issuer_url=public_url, resource_server_url=f"{public_url}/mcp", required_scopes=["memory"], validate_token_resource=False)
    server: MCPServer = build_server(backend_factory=backend, token_verifier=ApiKeyVerifier(service.db), auth=auth)
    app = server.streamable_http_app(
        stateless_http=True,
        json_response=True,
        max_request_body_size=MAX_BODY_BYTES,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts, allowed_origins=origins),
    )
    return server, app
