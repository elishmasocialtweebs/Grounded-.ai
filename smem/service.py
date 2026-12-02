"""The service layer: ties ingestion, fact extraction, memory and search together."""

from __future__ import annotations

import json
import logging

import numpy as np

from .bm25 import bm25_rank
from .config import Settings, get_settings
from .db import Database, now
from .embed import Embedder, EmbeddingError, build_embedder, from_blob, to_blob
from .ingest import IngestError, check_url, fetch_url
from .extract import ExtractionError, Extractor, Fact, RuleExtractor, build_extractor
from .memory import ACTIVE, MemoryStore
from .text import chunk_text

log = logging.getLogger(__name__)

MODES = ("hybrid", "memories", "documents")
RRF_K = 60          # reciprocal rank fusion constant
VECTOR_POOL = 50    # how many meaning-based matches are considered before fusing
MAX_RRF = 2.0 / (RRF_K + 1)  # the best possible fused score: first place in both rankings
_AUTO = object()    # "choose the embedder from the settings"


class NotFound(LookupError):
    pass


def rrf(*ranked_lists: list[int]) -> dict[int, float]:
    """Reciprocal rank fusion: merge several ranked id lists into one score per id."""
    scores: dict[int, float] = {}
    for ids in ranked_lists:
        for rank, i in enumerate(ids, start=1):
            scores[i] = scores.get(i, 0.0) + 1.0 / (RRF_K + rank)
    return scores


class MemoryService:
    def __init__(self, db: Database, extractor: Extractor | None = None, settings: Settings | None = None, embedder: Embedder | None | object = _AUTO):
        self.db = db
        self.settings = settings or get_settings()
        self.extractor = extractor or build_extractor(self.settings)
        self.embedder: Embedder | None = build_embedder(self.settings) if embedder is _AUTO else embedder  # type: ignore[assignment]
        self.memories = MemoryStore(db)
        self.min_similarity = self._min_similarity()

    def _min_similarity(self) -> float:
        if self.settings.min_similarity.strip():
            return float(self.settings.min_similarity)
        return float(self.embedder.default_min_similarity) if self.embedder else 0.0

    # ---- embeddings -----------------------------------------------------------
    def _embed(self, texts: list[str]) -> np.ndarray | None:
        """Embed texts, or return None if there is no embedder or it failed (search then uses keywords only)."""
        if not self.embedder or not texts:
            return None
        try:
            return self.embedder.embed(texts)
        except EmbeddingError as exc:
            log.warning("embedding failed, keyword search only for these items: %s", exc)
            return None

    def _store_vectors(self, table: str, ids: list[int], texts: list[str]) -> int:
        vectors = self._embed(texts)
        if vectors is None or len(vectors) != len(ids):
            return 0
        with self.db.tx() as c:
            c.executemany(f"UPDATE {table} SET embedding=?, embed_model=? WHERE id=?",
                          [(to_blob(v), self.embedder.name, i) for v, i in zip(vectors, ids)])  # type: ignore[union-attr]
        return len(ids)

    @staticmethod
    def _memory_text(row: dict) -> str:
        return f'{row["subject"]} {str(row["attribute"]).replace("_", " ")}: {row["text"]}'

    def reindex(self, tenant_id: int, limit: int = 2000) -> dict:
        """Embed anything stored without a vector, or with a vector from a different model."""
        if not self.embedder:
            return {"embedded": 0, "note": "embeddings are switched off"}
        done = 0
        chunks = self.db.query("SELECT id, text FROM chunks WHERE tenant_id=? AND (embedding IS NULL OR embed_model IS NOT ?) LIMIT ?",
                               (tenant_id, self.embedder.name, limit))
        for i in range(0, len(chunks), 64):
            part = chunks[i : i + 64]
            done += self._store_vectors("chunks", [r["id"] for r in part], [r["text"] for r in part])
        mems = self.db.query("SELECT * FROM memories WHERE tenant_id=? AND status=? AND (embedding IS NULL OR embed_model IS NOT ?) LIMIT ?",
                             (tenant_id, ACTIVE, self.embedder.name, limit))
        for i in range(0, len(mems), 64):
            part = mems[i : i + 64]
            done += self._store_vectors("memories", [r["id"] for r in part], [self._memory_text(dict(r)) for r in part])
        return {"embedded": done, "model": self.embedder.name}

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
                     metadata: dict | None = None, extract_facts: bool = False, subject: str = "user",
                     connection_id: int | None = None, external_id: str | None = None, content_hash: str | None = None) -> dict:
        text = (text or "").strip()
        if not text:
            raise ValueError("there is no text to store")
        chunks = chunk_text(text, self.settings.chunk_words, self.settings.chunk_overlap)
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO documents(tenant_id, namespace, title, source, kind, metadata, created_at, connection_id, external_id, content_hash, chunk_overlap) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (tenant_id, namespace, (title or "Untitled")[:200], source[:500], kind, json.dumps(metadata or {})[:4000], now(),
                 connection_id, external_id, content_hash, self.settings.chunk_overlap),
            )
            doc_id = int(cur.lastrowid)
            c.executemany(
                "INSERT INTO chunks(tenant_id, namespace, document_id, position, text) VALUES (?,?,?,?,?)",
                [(tenant_id, namespace, doc_id, i, ch) for i, ch in enumerate(chunks)],
            )
        embedded = 0
        if self.embedder:
            rows = self.db.query("SELECT id, text FROM chunks WHERE document_id=? ORDER BY position", (doc_id,))
            for i in range(0, len(rows), 64):
                part = rows[i : i + 64]
                embedded += self._store_vectors("chunks", [r["id"] for r in part], [r["text"] for r in part])
        result: dict = {"document_id": doc_id, "chunks": len(chunks), "embedded": embedded, "memories": None}
        if extract_facts:
            result["memories"] = self._remember(tenant_id, namespace, text, subject, doc_id)
        return result

    def add_url(self, tenant_id: int, namespace: str, url: str, title: str = "Untitled", metadata: dict | None = None,
                extract_facts: bool = False, subject: str = "user") -> dict:
        """Fetch a public web page and store it. Raises IngestError for private addresses and unreadable pages."""
        check_url(url)
        text, page_title = fetch_url(url)
        title = title if title != "Untitled" else (page_title or url)
        return self.add_document(tenant_id, namespace, title, text, url, "url", metadata, extract_facts, subject)

    def _remember(self, tenant_id: int, namespace: str, text: str, subject: str, doc_id: int | None) -> dict:
        facts, used, warning = self._extract(text, subject)
        counts = self.memories.apply(tenant_id, namespace, facts, source_doc_id=doc_id)
        new_ids = counts.pop("_new_ids", [])
        if new_ids and self.embedder:
            rows = [dict(r) for r in self.db.query(f"SELECT * FROM memories WHERE id IN ({','.join('?' * len(new_ids))})", tuple(new_ids))]
            self._store_vectors("memories", [r["id"] for r in rows], [self._memory_text(r) for r in rows])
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
            for table in ("memories", "chunks", "documents", "connections"):
                counts[table] = c.execute(f"DELETE FROM {table} WHERE tenant_id=? AND namespace=?", (tenant_id, namespace)).rowcount
        return {"namespace": namespace, "deleted": counts}

    def get_document(self, tenant_id: int, namespace: str, document_id: int, max_chars: int = 100_000) -> dict:
        """One document with its full text, rebuilt from its overlapping passages. Scoped to tenant AND namespace."""
        rows = self.db.query("SELECT id, title, source, kind, created_at, chunk_overlap FROM documents WHERE id=? AND tenant_id=? AND namespace=?",
                             (document_id, tenant_id, namespace))
        if not rows:
            raise NotFound("document not found")
        d = rows[0]
        overlap = d["chunk_overlap"] if d["chunk_overlap"] is not None else self.settings.chunk_overlap
        chunks = [r["text"] for r in self.db.query("SELECT text FROM chunks WHERE document_id=? ORDER BY position", (document_id,))]
        words = chunks[0].split() if chunks else []
        for c in chunks[1:]:
            words.extend(c.split()[overlap:])  # every window after the first repeats its first `overlap` words
        text = " ".join(words)
        truncated = len(text) > max_chars
        return {"id": d["id"], "title": d["title"], "source": d["source"], "kind": d["kind"], "created_at": d["created_at"],
                "text": text[:max_chars], "truncated": truncated}

    def get_memory(self, tenant_id: int, namespace: str, memory_id: int) -> dict:
        rows = self.db.query("SELECT * FROM memories WHERE id=? AND tenant_id=? AND namespace=? AND status=?", (memory_id, tenant_id, namespace, ACTIVE))
        if not rows:
            raise NotFound("memory not found")
        return dict(rows[0])

    def list_documents(self, tenant_id: int, namespace: str) -> list[dict]:
        rows = self.db.query(
            "SELECT id, title, source, kind, created_at FROM documents WHERE tenant_id=? AND namespace=? ORDER BY id DESC",
            (tenant_id, namespace),
        )
        return [dict(r) for r in rows]

    # ---- search ----------------------------------------------------------------
    def _vector_ranked(self, table: str, tenant_id: int, namespace: str, qvec: np.ndarray | None) -> list[tuple[int, float]]:
        """(id, similarity) for the closest stored vectors, best first. Only vectors from the current model are compared."""
        if qvec is None or not self.embedder:
            return []
        extra = " AND status='active'" if table == "memories" else ""
        rows = self.db.query(
            f"SELECT id, embedding FROM {table} WHERE tenant_id=? AND namespace=? AND embedding IS NOT NULL AND embed_model=?{extra}",
            (tenant_id, namespace, self.embedder.name),
        )
        if not rows:
            return []
        matrix = np.vstack([from_blob(r["embedding"]) for r in rows])
        if matrix.shape[1] != qvec.shape[0]:
            return []
        sims = matrix @ qvec
        order = np.argsort(-sims)[:VECTOR_POOL]
        return [(int(rows[i]["id"]), float(sims[i])) for i in order if sims[i] >= self.min_similarity]

    def search_documents(self, tenant_id: int, namespace: str, query: str, limit: int = 10, qvec: np.ndarray | None = None) -> list[dict]:
        rows = self.db.query(
            "SELECT c.id AS id, c.text AS text, c.document_id AS document_id, d.title AS title, d.source AS source "
            "FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.tenant_id=? AND c.namespace=?",
            (tenant_id, namespace),
        )
        by_id = {r["id"]: r for r in rows}
        keyword = bm25_rank(query, [(r["id"], r["text"]) for r in rows])
        vector = self._vector_ranked("chunks", tenant_id, namespace, qvec)
        return self._fuse(keyword, vector, by_id, limit, lambda r: {
            "type": "chunk", "text": r["text"], "document_id": r["document_id"], "title": r["title"], "source": r["source"]})

    def search_memories(self, tenant_id: int, namespace: str, query: str, limit: int = 10, qvec: np.ndarray | None = None) -> list[dict]:
        rows = self.db.query(
            "SELECT id, subject, attribute, value, text, kind FROM memories WHERE tenant_id=? AND namespace=? AND status=?",
            (tenant_id, namespace, ACTIVE),
        )
        by_id = {r["id"]: r for r in rows}
        keyword = bm25_rank(query, [(r["id"], f'{r["subject"]} {r["attribute"].replace("_", " ")} {r["text"]}') for r in rows])
        vector = self._vector_ranked("memories", tenant_id, namespace, qvec)
        return self._fuse(keyword, vector, by_id, limit, lambda r: {
            "type": "memory", "text": r["text"], "subject": r["subject"], "attribute": r["attribute"], "kind": r["kind"]})

    @staticmethod
    def _fuse(keyword: list[tuple[int, float]], vector: list[tuple[int, float]], by_id: dict, limit: int, shape) -> list[dict]:  # noqa: ANN001
        """Merge keyword and meaning rankings. `match` says which one found each result."""
        k_ids, v_ids = [i for i, _ in keyword], [i for i, _ in vector]
        sims = dict(vector)
        scores = rrf(k_ids, v_ids)
        out = []
        for i, score in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]:
            row = by_id.get(i)
            if row is None:
                continue
            match = "both" if i in k_ids and i in v_ids else "keyword" if i in k_ids else "meaning"
            # An absolute 0..1 scale: 1.0 = first in both rankings, about 0.5 = first in only one. Never rescaled per
            # list, so a weak best match cannot outrank a strong one from another list.
            item = {"id": i, "score": round(min(score / MAX_RRF, 1.0), 4), "match": match, **shape(row)}
            if i in sims:
                item["similarity"] = round(sims[i], 4)
            out.append(item)
        return out

    def search(self, tenant_id: int, namespace: str, query: str, mode: str = "hybrid", limit: int = 10) -> list[dict]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}")
        limit = max(1, min(limit, 50))
        qvec = None
        if self.embedder:
            emb = self._embed([query])
            qvec = emb[0] if emb is not None else None
        mem = self.search_memories(tenant_id, namespace, query, limit, qvec) if mode in ("hybrid", "memories") else []
        docs = self.search_documents(tenant_id, namespace, query, limit, qvec) if mode in ("hybrid", "documents") else []
        if mode != "hybrid":
            return (mem or docs)[:limit]
        # Both lists are already on the same absolute scale. Memories get a small boost: they are distilled.
        for group, weight in ((mem, 1.0), (docs, 0.9)):
            for r in group:
                r["score"] = round(weight * r["score"], 4)
        return sorted(mem + docs, key=lambda r: -r["score"])[:limit]

    def profile(self, tenant_id: int, namespace: str, subject: str = "user") -> dict:
        return self.memories.profile(tenant_id, namespace, subject, self.settings.dynamic_days)
