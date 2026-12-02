"""The service layer: ties ingestion, fact extraction, memory and search together."""

from __future__ import annotations

import json

from .bm25 import bm25_rank
from .config import Settings, get_settings
from .db import Database, now
from .extract import ExtractionError, Extractor, Fact, RuleExtractor, build_extractor
from .memory import MemoryStore
from .text import chunk_text

MODES = ("hybrid", "memories", "documents")


class NotFound(LookupError):
    pass


class MemoryService:
    def __init__(self, db: Database, extractor: Extractor | None = None, settings: Settings | None = None):
        self.db = db
        self.settings = settings or get_settings()
        self.extractor = extractor or build_extractor(self.settings.anthropic_api_key, self.settings.anthropic_model, self.settings.llm_timeout)
        self.memories = MemoryStore(db)

    # ---- extraction ---------------------------------------------------------
    def _extract(self, text: str, subject: str) -> tuple[list[Fact], str, str | None]:
        """Run the configured extractor; fall back to simple rules if the model is unavailable."""
        try:
            return self.extractor.extract(text, subject), self.extractor.name, None
        except ExtractionError as exc:
            facts = RuleExtractor().extract(text, subject)
            return facts, "rules", f"{exc}; used simple rules instead"

    # ---- documents ----------------------------------------------------------
    def add_document(self, tenant_id: int, namespace: str, title: str, text: str, source: str = "", kind: str = "text",
                     metadata: dict | None = None, extract_facts: bool = False, subject: str = "user") -> dict:
        text = (text or "").strip()
        if not text:
            raise ValueError("there is no text to store")
        chunks = chunk_text(text, self.settings.chunk_words, self.settings.chunk_overlap)
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO documents(tenant_id, namespace, title, source, kind, metadata, created_at) VALUES (?,?,?,?,?,?,?)",
                (tenant_id, namespace, (title or "Untitled")[:200], source[:500], kind, json.dumps(metadata or {})[:4000], now()),
            )
            doc_id = int(cur.lastrowid)
            c.executemany(
                "INSERT INTO chunks(tenant_id, namespace, document_id, position, text) VALUES (?,?,?,?,?)",
                [(tenant_id, namespace, doc_id, i, ch) for i, ch in enumerate(chunks)],
            )
        result: dict = {"document_id": doc_id, "chunks": len(chunks), "memories": None}
        if extract_facts:
            result["memories"] = self._remember(tenant_id, namespace, text, subject, doc_id)
        return result

    def _remember(self, tenant_id: int, namespace: str, text: str, subject: str, doc_id: int | None) -> dict:
        facts, used, warning = self._extract(text, subject)
        counts = self.memories.apply(tenant_id, namespace, facts, source_doc_id=doc_id)
        out = {**counts, "extractor": used, "facts_found": len(facts)}
        if warning:
            out["warning"] = warning
        return out

    def add_conversation(self, tenant_id: int, namespace: str, messages: list[dict], subject: str = "user", title: str = "Conversation") -> dict:
        """Store a chat and learn facts from what the user said."""
        lines = [f'{m["role"]}: {m["content"]}' for m in messages if m.get("content")]
        user_text = "\n".join(m["content"] for m in messages if m.get("role") == "user" and m.get("content"))
        if not lines:
            raise ValueError("the conversation is empty")
        doc = self.add_document(tenant_id, namespace, title, "\n".join(lines), kind="conversation")
        doc["memories"] = self._remember(tenant_id, namespace, user_text, subject, doc["document_id"]) if user_text else None
        return doc

    def add_memory_text(self, tenant_id: int, namespace: str, text: str, subject: str = "user") -> dict:
        """Learn facts from a short statement, without storing it as a document."""
        if not (text or "").strip():
            raise ValueError("there is no text to learn from")
        return self._remember(tenant_id, namespace, text, subject, None)

    def delete_document(self, tenant_id: int, document_id: int) -> dict:
        rows = self.db.query("SELECT id FROM documents WHERE id=? AND tenant_id=?", (document_id, tenant_id))
        if not rows:
            raise NotFound("document not found")
        forgotten = self.memories.forget_from_document(tenant_id, document_id)
        with self.db.tx() as c:
            c.execute("DELETE FROM documents WHERE id=? AND tenant_id=?", (document_id, tenant_id))
        return {"deleted": document_id, "memories_forgotten": forgotten}

    def delete_namespace(self, tenant_id: int, namespace: str) -> dict:
        with self.db.tx() as c:
            counts = {}
            for table in ("memories", "chunks", "documents"):
                counts[table] = c.execute(f"DELETE FROM {table} WHERE tenant_id=? AND namespace=?", (tenant_id, namespace)).rowcount
        return {"namespace": namespace, "deleted": counts}

    def list_documents(self, tenant_id: int, namespace: str) -> list[dict]:
        rows = self.db.query(
            "SELECT id, title, source, kind, created_at FROM documents WHERE tenant_id=? AND namespace=? ORDER BY id DESC",
            (tenant_id, namespace),
        )
        return [dict(r) for r in rows]

    # ---- search ----------------------------------------------------------------
    def search_documents(self, tenant_id: int, namespace: str, query: str, limit: int = 10) -> list[dict]:
        rows = self.db.query(
            "SELECT c.id AS id, c.text AS text, c.document_id AS document_id, d.title AS title, d.source AS source "
            "FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.tenant_id=? AND c.namespace=?",
            (tenant_id, namespace),
        )
        by_id = {r["id"]: r for r in rows}
        ranked = bm25_rank(query, [(r["id"], r["text"]) for r in rows])
        return [{"type": "chunk", "id": i, "score": round(s, 4), "text": by_id[i]["text"], "document_id": by_id[i]["document_id"],
                 "title": by_id[i]["title"], "source": by_id[i]["source"]} for i, s in ranked[:limit]]

    def search(self, tenant_id: int, namespace: str, query: str, mode: str = "hybrid", limit: int = 10) -> list[dict]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}")
        limit = max(1, min(limit, 50))
        mem = self.memories.search(tenant_id, namespace, query, limit) if mode in ("hybrid", "memories") else []
        docs = self.search_documents(tenant_id, namespace, query, limit) if mode in ("hybrid", "documents") else []
        if mode != "hybrid":
            return (mem or docs)[:limit]
        # Put both lists on one 0..1 scale, then merge. Memories get a small boost: they are distilled.
        for group, weight in ((mem, 1.0), (docs, 0.9)):
            top = max((r["score"] for r in group), default=0) or 1.0
            for r in group:
                r["score"] = round(weight * r["score"] / top, 4)
        return sorted(mem + docs, key=lambda r: -r["score"])[:limit]

    def profile(self, tenant_id: int, namespace: str, subject: str = "user") -> dict:
        return self.memories.profile(tenant_id, namespace, subject, self.settings.dynamic_days)
