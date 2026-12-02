"""The REST API. Every route except /health needs `Authorization: Bearer <api key>`.

The tenant comes from the key, never from the request body, so one tenant cannot read another's data.

Note: this file deliberately does not use `from __future__ import annotations`. FastAPI resolves the
`Depends(...)` aliases inside create_app() from the real annotation objects; as strings they would be
read as ordinary query parameters and the routes would be left unprotected.
"""

import hmac
import sys
from contextlib import asynccontextmanager
import re
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from . import preflight
from .config import Settings, get_settings
from .ratelimit import RateLimitMiddleware
from .db import Database
from .embed import Embedder
from .extract import Extractor
from .ingest import IngestError, load_bytes
from .validation import check_namespace
from .connectors import REGISTRY, ConnectorError
from .secrets import SecretBox
from .service import MemoryService, NotFound
from .sync import Busy, ConnectionService

def _ns(value: str) -> str:
    try:
        return check_namespace(value)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class DocumentIn(BaseModel):
    namespace: str = "default"
    title: str = Field("Untitled", max_length=200)
    content: str | None = Field(None, max_length=2_000_000)
    url: str | None = Field(None, max_length=2000)
    source: str = Field("", max_length=500)
    metadata: dict = Field(default_factory=dict)
    extract_facts: bool = False
    subject: str = Field("user", max_length=80)


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(max_length=20_000)


class ConversationIn(BaseModel):
    namespace: str = "default"
    messages: list[Message] = Field(min_length=1, max_length=200)
    subject: str = Field("user", max_length=80)
    title: str = Field("Conversation", max_length=200)


class MemoryIn(BaseModel):
    namespace: str = "default"
    text: str = Field(max_length=20_000)
    subject: str = Field("user", max_length=80)


class SearchIn(BaseModel):
    q: str = Field(min_length=1, max_length=1000)
    namespace: str = "default"
    mode: Literal["hybrid", "memories", "documents"] = "hybrid"
    limit: int = Field(10, ge=1, le=50)


class ConnectionIn(BaseModel):
    namespace: str = "default"
    type: str = Field(max_length=40)
    name: str = Field("", max_length=120)
    config: dict = Field(default_factory=dict)
    secret: str | None = Field(None, max_length=500)
    extract_facts: bool = False


class TenantIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)


_AUTO = object()


def create_app(settings: Settings | None = None, db: Database | None = None, extractor: Extractor | None = None,
               embedder: Embedder | None | object = _AUTO, client_factory=None, rate_clock=None) -> FastAPI:  # noqa: ANN001
    settings = settings or get_settings()
    if settings.env == "production":
        errors, warnings = preflight.check(settings)
        for w in warnings:
            print(f"smem warning: {w}", file=sys.stderr)
        if errors:
            raise SystemExit("smem refuses to start in production:\n  - " + "\n  - ".join(errors))
    db = db or Database(settings.db_path)
    service = MemoryService(db, extractor, settings) if embedder is _AUTO else MemoryService(db, extractor, settings, embedder)  # type: ignore[arg-type]
    from .sync import default_client

    connections = ConnectionService(db, service, SecretBox(settings.secret_key), client_factory or default_client)

    mcp_app = oauth_provider = None
    if settings.mcp_http:
        from .mcp_http import build_http_mcp

        _, mcp_app, oauth_provider = build_http_mcp(service, connections, settings.public_url, settings.mcp_namespace)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # the MCP part needs its own start-up and shut-down
        if mcp_app is None:
            yield
        else:
            async with mcp_app.router.lifespan_context(mcp_app):
                yield

    app = FastAPI(lifespan=lifespan, title="smem", version="0.1.0", description="A memory layer for AI apps: documents, facts, profiles and search.")
    app.state.db, app.state.service = db, service
    app.add_middleware(RateLimitMiddleware, settings=settings, **({"clock": rate_clock} if rate_clock else {}))

    def tenant(authorization: Annotated[str | None, Header()] = None) -> int:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(401, "send your API key as 'Authorization: Bearer <key>'")
        tid = db.tenant_for_key(authorization[7:].strip())
        if tid is None:
            raise HTTPException(401, "invalid API key")
        return tid

    def admin(x_admin_key: Annotated[str | None, Header()] = None) -> None:
        if not settings.admin_key:
            raise HTTPException(404, "admin endpoint is disabled")
        if not x_admin_key or not hmac.compare_digest(x_admin_key, settings.admin_key):
            raise HTTPException(401, "invalid admin key")

    T = Annotated[int, Depends(tenant)]

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "extractor": service.extractor.name, "embeddings": service.embedder.name if service.embedder else "off"}

    # ---- admin: tenants ---------------------------------------------------
    @app.post("/v1/admin/tenants", dependencies=[Depends(admin)])
    def create_tenant(body: TenantIn) -> dict:
        tid, key = db.create_tenant(body.name)
        return {"tenant_id": tid, "api_key": key, "note": "store this key now; it is not shown again"}

    @app.delete("/v1/admin/tenants/{tenant_id}", dependencies=[Depends(admin)])
    def delete_tenant(tenant_id: int) -> dict:
        db.delete_tenant(tenant_id)
        return {"deleted": tenant_id}

    # ---- documents ----------------------------------------------------------
    @app.post("/v1/documents")
    def add_document(body: DocumentIn, tid: T) -> dict:
        ns = _ns(body.namespace)
        if bool(body.content) == bool(body.url):
            raise HTTPException(422, "send either 'content' or 'url'")
        try:
            if body.url:
                return service.add_url(tid, ns, body.url, body.title, body.metadata, body.extract_facts, body.subject)
            return service.add_document(tid, ns, body.title, body.content or "", body.source, "text", body.metadata, body.extract_facts, body.subject)
        except (IngestError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/v1/documents/upload")
    async def upload_document(tid: T, file: Annotated[UploadFile, File()], namespace: Annotated[str, Form()] = "default",
                              title: Annotated[str, Form()] = "", extract_facts: Annotated[bool, Form()] = False) -> dict:
        ns = _ns(namespace)
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, "file is too large")
        try:
            text, kind = load_bytes(data, file.filename or "")
            return service.add_document(tid, ns, title or file.filename or "Untitled", text, file.filename or "", kind, {}, extract_facts)
        except (IngestError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/v1/documents")
    def list_documents(tid: T, namespace: str = "default") -> dict:
        return {"documents": service.list_documents(tid, _ns(namespace))}

    @app.delete("/v1/documents/{document_id}")
    def delete_document(document_id: int, tid: T) -> dict:
        try:
            return service.delete_document(tid, document_id)
        except NotFound as exc:
            raise HTTPException(404, str(exc)) from exc

    # ---- conversations and memories ---------------------------------------
    @app.post("/v1/conversations")
    def add_conversation(body: ConversationIn, tid: T) -> dict:
        try:
            return service.add_conversation(tid, _ns(body.namespace), [m.model_dump() for m in body.messages], body.subject, body.title)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/v1/memories")
    def add_memory(body: MemoryIn, tid: T) -> dict:
        try:
            return service.add_memory_text(tid, _ns(body.namespace), body.text, body.subject)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/v1/memories")
    def list_memories(tid: T, namespace: str = "default", status: Literal["active", "superseded", "forgotten"] = "active", limit: int = Query(100, ge=1, le=1000)) -> dict:
        return {"memories": service.memories.list(tid, _ns(namespace), status, limit)}

    @app.get("/v1/memories/history")
    def memory_history(tid: T, subject: str, attribute: str, namespace: str = "default") -> dict:
        return {"history": service.memories.history(tid, _ns(namespace), subject, attribute)}

    @app.delete("/v1/memories/{memory_id}")
    def forget_memory(memory_id: int, tid: T, namespace: str = "default") -> dict:
        if not service.memories.forget(tid, _ns(namespace), memory_id):
            raise HTTPException(404, "memory not found")
        return {"forgotten": memory_id}

    # ---- search and profile ---------------------------------------------------
    @app.post("/v1/search")
    def search(body: SearchIn, tid: T) -> dict:
        return {"results": service.search(tid, _ns(body.namespace), body.q, body.mode, body.limit)}

    @app.get("/v1/profile")
    def profile(tid: T, namespace: str = "default", subject: str = "user") -> dict:
        return service.profile(tid, _ns(namespace), subject)

    # ---- connectors ------------------------------------------------------------
    @app.get("/v1/connections/types")
    def connection_types() -> dict:
        return {"types": [{"type": c.type, "needs_secret": c.needs_secret, "help": c.help} for c in REGISTRY.values()]}

    @app.post("/v1/connections")
    def create_connection(body: ConnectionIn, tid: T) -> dict:
        try:
            return connections.create(tid, _ns(body.namespace), body.type, body.name, body.config, body.secret, body.extract_facts)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/v1/connections")
    def list_connections(tid: T, namespace: str | None = None) -> dict:
        return {"connections": connections.list(tid, _ns(namespace) if namespace else None)}

    @app.post("/v1/connections/{connection_id}/sync")
    def sync_connection(connection_id: int, tid: T) -> dict:
        try:
            return connections.sync(tid, connection_id)
        except NotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except Busy as exc:
            raise HTTPException(409, str(exc)) from exc
        except ConnectorError as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.delete("/v1/connections/{connection_id}")
    def delete_connection(connection_id: int, tid: T, delete_documents: bool = True) -> dict:
        try:
            return connections.delete(tid, connection_id, delete_documents)
        except NotFound as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/v1/reindex")
    def reindex(tid: T) -> dict:
        """Embed anything stored without a vector (for example, data added before embeddings were switched on)."""
        return service.reindex(tid)

    @app.delete("/v1/namespaces/{namespace}")
    def delete_namespace(namespace: str, tid: T) -> dict:
        return service.delete_namespace(tid, _ns(namespace))

    if mcp_app is not None:
        from .oauth import consent_router

        app.include_router(consent_router(oauth_provider))
        app.mount("/", mcp_app)  # last, so every route above wins; the MCP address is /mcp
    return app
