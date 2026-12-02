"""Connections and syncing: store a link to an outside service, then keep its content in step.

A sync adds new items, re-reads changed ones (compared by a content hash), and removes items that disappeared
from the service, but only when the connector saw the complete listing. If anything fails part-way the saved
state is not advanced, so the next sync retries instead of skipping the failed items forever.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Callable

import httpx

from .connectors import ConnectorError, get_connector
from .db import Database, now
from .secrets import SecretBox, SecretsDisabled
from .service import MemoryService, NotFound


class Busy(RuntimeError):
    pass


def default_client(kind: str) -> httpx.Client:
    # The web crawler checks every redirect itself, so its client must not follow them. API connectors talk to
    # one known host and may follow redirects (httpx drops the Authorization header if the host changes).
    return httpx.Client(timeout=30, follow_redirects=(kind != "web"), headers={"User-Agent": "smem-connector"})


class ConnectionService:
    def __init__(self, db: Database, service: MemoryService, secrets: SecretBox, client_factory: Callable[[str], httpx.Client] = default_client):
        self.db, self.service, self.secrets, self.client_factory = db, service, secrets, client_factory
        self._running: set[int] = set()
        self._lock = threading.Lock()

    # ---- create / read / delete --------------------------------------------------
    def create(self, tenant_id: int, namespace: str, kind: str, name: str, config: dict, secret: str | None = None, extract_facts: bool = False) -> dict:
        connector = get_connector(kind)
        clean = connector.validate(config or {})
        if connector.needs_secret and not secret:
            raise ValueError(f"the {kind} connector needs a token (secret)")
        blob = None
        if secret:
            try:
                blob = self.secrets.encrypt(secret)
            except SecretsDisabled as exc:
                raise ValueError(str(exc)) from exc
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO connections(tenant_id, namespace, type, name, config, secret_enc, extract_facts, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (tenant_id, namespace, kind, (name or kind)[:120], json.dumps(clean), blob, int(extract_facts), now()),
            )
            cid = int(cur.lastrowid)
        return self.get(tenant_id, cid)

    @staticmethod
    def _public(row) -> dict:  # noqa: ANN001
        d = dict(row)
        d["has_secret"] = d.pop("secret_enc") is not None
        d["config"] = json.loads(d["config"])
        d.pop("state", None)
        d["extract_facts"] = bool(d["extract_facts"])
        return d

    def get(self, tenant_id: int, connection_id: int) -> dict:
        rows = self.db.query("SELECT * FROM connections WHERE id=? AND tenant_id=?", (connection_id, tenant_id))
        if not rows:
            raise NotFound("connection not found")
        return self._public(rows[0])

    def list(self, tenant_id: int, namespace: str | None = None) -> list[dict]:
        if namespace:
            rows = self.db.query("SELECT * FROM connections WHERE tenant_id=? AND namespace=? ORDER BY id", (tenant_id, namespace))
        else:
            rows = self.db.query("SELECT * FROM connections WHERE tenant_id=? ORDER BY id", (tenant_id,))
        return [self._public(r) for r in rows]

    def delete(self, tenant_id: int, connection_id: int, delete_documents: bool = True) -> dict:
        self.get(tenant_id, connection_id)
        removed = 0
        if delete_documents:
            for r in self.db.query("SELECT id FROM documents WHERE connection_id=? AND tenant_id=?", (connection_id, tenant_id)):
                self.service.delete_document(tenant_id, r["id"])
                removed += 1
        else:
            with self.db.tx() as c:
                c.execute("UPDATE documents SET connection_id=NULL, external_id=NULL WHERE connection_id=? AND tenant_id=?", (connection_id, tenant_id))
        with self.db.tx() as c:
            c.execute("DELETE FROM connections WHERE id=? AND tenant_id=?", (connection_id, tenant_id))
        return {"deleted": connection_id, "documents_removed": removed}

    # ---- sync ------------------------------------------------------------------------
    @staticmethod
    def _hash(title: str, text: str) -> str:
        return hashlib.sha256(f"{title}\0{text}".encode()).hexdigest()

    def sync(self, tenant_id: int, connection_id: int) -> dict:
        row = self.db.query("SELECT * FROM connections WHERE id=? AND tenant_id=?", (connection_id, tenant_id))
        if not row:
            raise NotFound("connection not found")
        conn = row[0]
        with self._lock:
            if connection_id in self._running:
                raise Busy("this connection is already syncing")
            self._running.add(connection_id)
        try:
            return self._sync(tenant_id, conn)
        finally:
            with self._lock:
                self._running.discard(connection_id)

    def _finish(self, connection_id: int, status: str, error: str | None, state: str | None) -> None:
        with self.db.tx() as c:
            if state is None:
                c.execute("UPDATE connections SET status=?, last_error=?, last_sync_at=? WHERE id=?", (status, error, now(), connection_id))
            else:
                c.execute("UPDATE connections SET status=?, last_error=?, last_sync_at=?, state=? WHERE id=?", (status, error, now(), state, connection_id))

    def _sync(self, tenant_id: int, conn) -> dict:  # noqa: ANN001
        cid, kind, namespace = int(conn["id"]), conn["type"], conn["namespace"]
        connector = get_connector(kind)
        config, state = json.loads(conn["config"]), json.loads(conn["state"] or "{}")
        try:
            secret = self.secrets.decrypt(conn["secret_enc"]) if conn["secret_enc"] else None
        except SecretsDisabled as exc:
            self._finish(cid, "error", str(exc), None)
            raise ConnectorError(str(exc)) from exc
        client = self.client_factory(kind)
        try:
            result = connector.fetch(config, secret, state, client)
        except ConnectorError as exc:
            self._finish(cid, "error", str(exc)[:500], None)
            raise
        finally:
            client.close()

        existing = {r["external_id"]: (r["id"], r["content_hash"]) for r in self.db.query(
            "SELECT id, external_id, content_hash FROM documents WHERE connection_id=? AND tenant_id=?", (cid, tenant_id))}
        summary = {"added": 0, "updated": 0, "unchanged": 0, "removed": 0, "errors": [], "notes": result.notes, "complete": result.complete}
        for item in result.items:
            digest = self._hash(item.title, item.text)
            old = existing.get(item.external_id)
            if old and old[1] == digest:
                continue  # fetched again but identical: counted as unchanged below
            try:
                if old:
                    self.service.delete_document(tenant_id, old[0])
                self.service.add_document(tenant_id, namespace, item.title, item.text, item.source, kind, {**item.metadata, "connector": kind},
                                          bool(conn["extract_facts"]), "user", cid, item.external_id, digest)
                summary["updated" if old else "added"] += 1
            except (ValueError, NotFound) as exc:
                summary["errors"].append(f"{item.external_id}: {exc}")
        # Everything that exists now and was neither added, updated nor failed is unchanged.
        summary["unchanged"] = max(0, len(result.seen_ids) - summary["added"] - summary["updated"] - len(summary["errors"]))
        if result.complete:
            for ext_id, (doc_id, _) in existing.items():
                if ext_id not in result.seen_ids:
                    self.service.delete_document(tenant_id, doc_id)
                    summary["removed"] += 1
        # Only move the remembered state forward if every item was stored; otherwise the next sync retries.
        ok = not summary["errors"]
        self._finish(cid, "ok" if ok else "partial", None if ok else f"{len(summary['errors'])} item(s) failed", json.dumps(result.state) if ok else None)
        return summary
