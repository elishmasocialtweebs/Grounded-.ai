"""SQLite storage. Every row that holds user content carries tenant_id and namespace.

Isolation rule: tenant_id is taken from the API key on the server, never from the request body,
and every query below filters on it. A namespace is a project or user space inside a tenant.
"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS api_keys (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id   INTEGER NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    key_hash    TEXT NOT NULL UNIQUE,
    prefix      TEXT NOT NULL,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id   INTEGER NOT NULL,
    namespace   TEXT NOT NULL,
    title       TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT '',
    kind        TEXT NOT NULL DEFAULT 'text',
    metadata    TEXT NOT NULL DEFAULT '{}',
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_documents_scope ON documents(tenant_id, namespace);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id   INTEGER NOT NULL,
    namespace   TEXT NOT NULL,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position    INTEGER NOT NULL,
    text        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_chunks_scope ON chunks(tenant_id, namespace);
CREATE TABLE IF NOT EXISTS memories (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     INTEGER NOT NULL,
    namespace     TEXT NOT NULL,
    subject       TEXT NOT NULL,
    attribute     TEXT NOT NULL,
    value         TEXT NOT NULL,
    text          TEXT NOT NULL,
    kind          TEXT NOT NULL DEFAULT 'static',
    status        TEXT NOT NULL DEFAULT 'active',
    confidence    REAL NOT NULL DEFAULT 0.8,
    source_doc_id INTEGER,
    supersedes_id INTEGER,
    created_at    REAL NOT NULL,
    last_seen_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_memories_scope ON memories(tenant_id, namespace, status);
CREATE TABLE IF NOT EXISTS connections (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id    INTEGER NOT NULL,
    namespace    TEXT NOT NULL,
    type         TEXT NOT NULL,
    name         TEXT NOT NULL,
    config       TEXT NOT NULL DEFAULT '{}',
    secret_enc   BLOB,
    state        TEXT NOT NULL DEFAULT '{}',
    extract_facts INTEGER NOT NULL DEFAULT 0,
    status       TEXT NOT NULL DEFAULT 'created',
    last_sync_at REAL,
    last_error   TEXT,
    created_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_connections_scope ON connections(tenant_id, namespace);
"""


OAUTH_SCHEMA = """
CREATE TABLE IF NOT EXISTS oauth_clients (
    client_id   TEXT PRIMARY KEY,
    info        TEXT NOT NULL,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS oauth_pending (
    id_hash     TEXT PRIMARY KEY,
    client_id   TEXT NOT NULL,
    params      TEXT NOT NULL,
    csrf_hash   TEXT,
    attempts    INTEGER NOT NULL DEFAULT 0,
    expires_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS oauth_codes (
    code_hash   TEXT PRIMARY KEY,
    tenant_id   INTEGER NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    client_id   TEXT NOT NULL,
    data        TEXT NOT NULL,
    used        INTEGER NOT NULL DEFAULT 0,
    expires_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS oauth_tokens (
    token_hash  TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    tenant_id   INTEGER NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    client_id   TEXT NOT NULL,
    scopes      TEXT NOT NULL,
    resource    TEXT,
    grant_id    TEXT NOT NULL,
    expires_at  REAL NOT NULL,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_oauth_tokens_grant ON oauth_tokens(grant_id);
"""


def now() -> float:
    return time.time()


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class Database:
    """One shared connection guarded by a lock. Fine for a prototype; swap for a pool later."""

    def __init__(self, path: str = "smem.db"):
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if path != ":memory:":
            # A server handles several requests at once: write-ahead logging lets readers and one writer work together,
            # and the timeout makes a busy writer wait a moment instead of failing.
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._lock = threading.RLock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.executescript(OAUTH_SCHEMA)
            self._migrate()
            self._conn.commit()

    def _migrate(self) -> None:
        """Add columns that older databases lack. Safe to run every start."""
        have = {r["name"] for r in self._conn.execute("PRAGMA table_info(documents)")}
        for col, typ in (("connection_id", "INTEGER"), ("external_id", "TEXT"), ("content_hash", "TEXT"), ("chunk_overlap", "INTEGER")):
            if col not in have:
                self._conn.execute(f"ALTER TABLE documents ADD COLUMN {col} {typ}")
        self._conn.execute("CREATE INDEX IF NOT EXISTS ix_documents_conn ON documents(connection_id, external_id)")
        for table in ("chunks", "memories"):
            have = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})")}
            if "embedding" not in have:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN embedding BLOB")
            if "embed_model" not in have:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN embed_model TEXT")

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---- tenants and keys -------------------------------------------------
    def create_tenant(self, name: str) -> tuple[int, str]:
        """Create a tenant and return (tenant_id, api_key). The key is shown once; only its hash is stored."""
        key = "sm_" + secrets.token_urlsafe(32)
        with self.tx() as c:
            cur = c.execute("INSERT INTO tenants(name, created_at) VALUES (?, ?)", (name, now()))
            tid = int(cur.lastrowid)
            c.execute(
                "INSERT INTO api_keys(tenant_id, key_hash, prefix, created_at) VALUES (?, ?, ?, ?)",
                (tid, hash_key(key), key[:8], now()),
            )
        return tid, key

    def tenant_for_key(self, key: str) -> int | None:
        rows = self.query("SELECT tenant_id FROM api_keys WHERE key_hash = ?", (hash_key(key),))
        return int(rows[0]["tenant_id"]) if rows else None

    def delete_tenant(self, tenant_id: int) -> None:
        """Erase everything a tenant owns."""
        with self.tx() as c:
            for table in ("memories", "chunks", "documents", "connections"):
                c.execute(f"DELETE FROM {table} WHERE tenant_id = ?", (tenant_id,))
            c.execute("DELETE FROM tenants WHERE id = ?", (tenant_id,))
