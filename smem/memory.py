"""The memory store: facts with history, contradiction handling, forgetting and user profiles.

Rules
  * A fact is (subject, attribute, value). "single" attributes (location, employer) hold one value at a
    time: a new, different value marks the old one "superseded" and links to it, so history is kept.
  * "many" attributes (likes, skills) keep every distinct value.
  * Seeing the same fact again refreshes last_seen_at instead of adding a duplicate.
  * Forgetting sets status "forgotten" (the row stays out of every read). Deleting a document forgets
    the facts that came from it.
"""

from __future__ import annotations

from .bm25 import bm25_rank
from .db import Database, now
from .extract import Fact

ACTIVE, SUPERSEDED, FORGOTTEN = "active", "superseded", "forgotten"


def _norm(s: str) -> str:
    return " ".join((s or "").lower().split())


class MemoryStore:
    def __init__(self, db: Database):
        self.db = db

    # ---- write -------------------------------------------------------------
    def apply(self, tenant_id: int, namespace: str, facts: list[Fact], source_doc_id: int | None = None, at: float | None = None) -> dict[str, int]:
        """Store facts. Returns counts: added, refreshed, superseded."""
        at = now() if at is None else at
        counts: dict = {"added": 0, "refreshed": 0, "superseded": 0, "_new_ids": []}
        with self.db.tx() as c:
            for f in facts:
                subj, attr, val = _norm(f.subject), f.attribute, _norm(f.value)
                active = c.execute(
                    "SELECT id, value FROM memories WHERE tenant_id=? AND namespace=? AND lower(subject)=? "
                    "AND attribute=? AND status=? ORDER BY id",
                    (tenant_id, namespace, subj, attr, ACTIVE),
                ).fetchall()
                same = [r for r in active if _norm(r["value"]) == val]
                if same:
                    c.execute("UPDATE memories SET last_seen_at=?, confidence=max(confidence, ?) WHERE id=?", (at, f.confidence, same[0]["id"]))
                    counts["refreshed"] += 1
                    continue
                supersedes = None
                if f.single and active:
                    for r in active:
                        c.execute("UPDATE memories SET status=? WHERE id=?", (SUPERSEDED, r["id"]))
                        counts["superseded"] += 1
                    supersedes = active[-1]["id"]
                cur = c.execute(
                    "INSERT INTO memories(tenant_id, namespace, subject, attribute, value, text, kind, status, confidence, "
                    "source_doc_id, supersedes_id, created_at, last_seen_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (tenant_id, namespace, f.subject.strip(), attr, f.value.strip(), f.text, f.kind, ACTIVE, f.confidence,
                     source_doc_id, supersedes, at, at),
                )
                counts["added"] += 1
                counts["_new_ids"].append(int(cur.lastrowid))
        return counts

    def forget(self, tenant_id: int, namespace: str, memory_id: int) -> bool:
        with self.db.tx() as c:
            cur = c.execute(
                "UPDATE memories SET status=? WHERE id=? AND tenant_id=? AND namespace=? AND status!=?",
                (FORGOTTEN, memory_id, tenant_id, namespace, FORGOTTEN),
            )
            return cur.rowcount > 0

    def forget_from_document(self, tenant_id: int, document_id: int) -> int:
        with self.db.tx() as c:
            cur = c.execute(
                "UPDATE memories SET status=? WHERE tenant_id=? AND source_doc_id=? AND status!=?",
                (FORGOTTEN, tenant_id, document_id, FORGOTTEN),
            )
            return cur.rowcount

    # ---- read --------------------------------------------------------------
    def list(self, tenant_id: int, namespace: str, status: str = ACTIVE, limit: int = 200) -> list[dict]:
        rows = self.db.query(
            "SELECT * FROM memories WHERE tenant_id=? AND namespace=? AND status=? ORDER BY last_seen_at DESC, id DESC LIMIT ?",
            (tenant_id, namespace, status, max(1, min(limit, 1000))),
        )
        return [dict(r) for r in rows]

    def history(self, tenant_id: int, namespace: str, subject: str, attribute: str) -> list[dict]:
        rows = self.db.query(
            "SELECT * FROM memories WHERE tenant_id=? AND namespace=? AND lower(subject)=? AND attribute=? "
            "AND status!=? ORDER BY created_at, id",
            (tenant_id, namespace, _norm(subject), attribute, FORGOTTEN),
        )
        return [dict(r) for r in rows]

    def search(self, tenant_id: int, namespace: str, query: str, limit: int = 10) -> list[dict]:
        rows = self.db.query(
            "SELECT id, subject, attribute, value, text, kind, last_seen_at FROM memories "
            "WHERE tenant_id=? AND namespace=? AND status=?",
            (tenant_id, namespace, ACTIVE),
        )
        by_id = {r["id"]: r for r in rows}
        ranked = bm25_rank(query, [(r["id"], f'{r["subject"]} {r["attribute"].replace("_", " ")} {r["text"]}') for r in rows])
        return [{"type": "memory", "id": i, "score": round(s, 4), "text": by_id[i]["text"], "subject": by_id[i]["subject"],
                 "attribute": by_id[i]["attribute"], "kind": by_id[i]["kind"]} for i, s in ranked[:limit]]

    def profile(self, tenant_id: int, namespace: str, subject: str = "user", dynamic_days: int = 30, at: float | None = None) -> dict:
        """A short summary of one subject: lasting facts, plus recent activity seen within `dynamic_days`."""
        at = now() if at is None else at
        cutoff = at - dynamic_days * 86400
        rows = self.db.query(
            "SELECT attribute, value, text, kind, last_seen_at FROM memories WHERE tenant_id=? AND namespace=? "
            "AND lower(subject)=? AND status=? ORDER BY attribute, id",
            (tenant_id, namespace, _norm(subject), ACTIVE),
        )
        static = [r["text"] for r in rows if r["kind"] == "static"]
        dynamic = [r["text"] for r in sorted(rows, key=lambda r: -r["last_seen_at"]) if r["kind"] == "dynamic" and r["last_seen_at"] >= cutoff]
        return {"subject": subject, "static": static, "dynamic": dynamic}
