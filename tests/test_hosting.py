"""Hosting readiness: rate limits, the production start-up check, database settings under load, and backups."""

import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

from smem import preflight
from smem.api import create_app
from smem.backup import BackupError, backup_database
from smem.config import Settings
from smem.db import Database
from smem.extract import RuleExtractor
from smem.ratelimit import SlidingWindow, client_address, credential_id
from smem.secrets import generate_key
from smem.service import MemoryService
from tests.conftest import auth


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


def app_with(db, clock=None, **settings):
    base = dict(db_path=":memory:", embeddings="none", admin_key="admin-secret")
    base.update(settings)
    return TestClient(create_app(Settings(**base), db, RuleExtractor(), None, rate_clock=clock))


# ---- the sliding window ------------------------------------------------------------------------
def test_window_allows_up_to_the_limit_then_recovers():
    c = Clock()
    w = SlidingWindow(c)
    assert [w.hit("k", 3) for _ in range(4)] == [True, True, True, False]
    assert w.retry_after("k") == 61 or 1 <= w.retry_after("k") <= 61
    c.advance(30)
    assert w.hit("k", 3) is False
    c.advance(31)
    assert w.hit("k", 3) is True
    assert w.hit("other", 1) is True  # keys are independent


def test_a_limit_of_zero_switches_it_off_and_refused_hits_are_not_counted():
    w = SlidingWindow(Clock())
    assert all(w.hit("k", 0) for _ in range(100))
    for _ in range(5):
        w.hit("j", 2)
    assert w.count("j") == 2


def test_the_tracker_forgets_the_oldest_callers_instead_of_growing_forever(monkeypatch):
    import smem.ratelimit as rl

    monkeypatch.setattr(rl, "MAX_TRACKED", 50)
    w = SlidingWindow(Clock())
    for i in range(500):
        w.hit(f"ip{i}", 5)
    assert len(w._hits) <= 51


# ---- the middleware -------------------------------------------------------------------------------
def test_a_key_that_sends_too_many_requests_is_told_to_wait_and_others_are_unaffected(db, tenant_a, tenant_b):
    (_, ka), (_, kb) = tenant_a, tenant_b
    c = app_with(db, Clock(), rate_limit=5)
    assert [c.get("/v1/profile", headers=auth(ka)).status_code for _ in range(5)] == [200] * 5
    r = c.get("/v1/profile", headers=auth(ka))
    assert r.status_code == 429 and r.json()["detail"].startswith("too many requests") and int(r.headers["retry-after"]) >= 1
    assert ka not in r.text
    assert c.get("/v1/profile", headers=auth(kb)).status_code == 200  # another customer is fine


def test_the_limit_resets_after_a_minute(db, tenant_a):
    clock = Clock()
    c = app_with(db, clock, rate_limit=2)
    k = tenant_a[1]
    assert [c.get("/v1/profile", headers=auth(k)).status_code for _ in range(3)] == [200, 200, 429]
    clock.advance(61)
    assert c.get("/v1/profile", headers=auth(k)).status_code == 200


def test_an_address_cannot_get_around_the_key_limit_by_using_many_keys(db):
    keys = [db.create_tenant(f"t{i}")[1] for i in range(4)]
    c = app_with(db, Clock(), rate_limit=100, rate_limit_ip=6)
    codes = [c.get("/v1/profile", headers=auth(keys[i % 4])).status_code for i in range(8)]
    assert codes[:6] == [200] * 6 and codes[6:] == [429, 429]


def test_health_is_never_limited(db):
    c = app_with(db, Clock(), rate_limit_ip=1)
    c.get("/v1/profile")
    assert all(c.get("/health").status_code == 200 for _ in range(10))


def test_repeated_wrong_keys_block_the_address_for_a_minute(db, tenant_a):
    clock = Clock()
    c = app_with(db, clock, auth_fail_limit=3)
    assert [c.get("/v1/profile", headers=auth("sm_wrong")).status_code for _ in range(3)] == [401] * 3
    blocked = c.get("/v1/profile", headers=auth(tenant_a[1]))  # even the right key is held back from this address
    assert blocked.status_code == 429 and "refused" in blocked.json()["detail"]
    clock.advance(61)
    assert c.get("/v1/profile", headers=auth(tenant_a[1])).status_code == 200


def test_the_admin_routes_have_their_own_much_lower_limit(db):
    c = app_with(db, Clock(), admin_rate_limit=2)
    codes = [c.post("/v1/admin/tenants", json={"name": "x"}, headers={"X-Admin-Key": "admin-secret"}).status_code for _ in range(4)]
    assert codes == [200, 200, 429, 429]


def test_an_announced_huge_body_is_refused_before_it_is_read(db, tenant_a):
    c = app_with(db, Clock())
    r = c.post("/v1/memories", content=b"x", headers={**auth(tenant_a[1]), "Content-Length": str(50 * 1024 * 1024), "Content-Type": "application/json"})
    assert r.status_code == 413


def test_forwarded_for_is_trusted_only_when_asked(db):
    def scope(xff):
        return {"client": ("10.0.0.1", 1234), "headers": [(b"x-forwarded-for", xff)]}

    assert client_address(scope(b"1.1.1.1, 2.2.2.2"), trust_proxy=True) == "2.2.2.2"   # the entry the trusted proxy added
    assert client_address(scope(b"1.1.1.1, 2.2.2.2"), trust_proxy=False) == "10.0.0.1"  # otherwise a caller could pick its own address
    assert client_address({"client": None, "headers": []}, False) == "unknown"
    # in practice: rotating the header does not escape the limit unless the proxy is trusted
    c = app_with(db, Clock(), rate_limit_ip=3, trust_proxy=False)
    codes = [c.get("/v1/profile", headers={"X-Forwarded-For": f"9.9.9.{i}"}).status_code for i in range(5)]
    assert codes[3:] == [429, 429]
    d = app_with(db, Clock(), rate_limit_ip=3, trust_proxy=True)
    codes = [d.get("/v1/profile", headers={"X-Forwarded-For": f"9.9.9.{i}"}).status_code for i in range(5)]
    assert 429 not in codes  # each forwarded address counts separately


def test_keys_are_only_ever_kept_as_a_hash_in_the_limiter():
    ident = credential_id({"headers": [(b"authorization", b"Bearer sm_SECRETKEY")]})
    assert ident.startswith("k:") and "SECRETKEY" not in ident
    assert credential_id({"headers": []}) is None and credential_id({"headers": [(b"authorization", b"Bearer ")]}) is None


# ---- the production start-up check --------------------------------------------------------------------
GOOD = dict(env="production", admin_key="a" * 32, db_path="/data/smem.db", mcp_http=True, public_url="https://memory.example.com",
            trust_proxy=True, secret_key=generate_key(), embed_cache="/data/models", embeddings="local")


def test_a_good_production_setup_has_no_errors_and_no_warnings():
    assert preflight.check(Settings(**GOOD)) == ([], [])


@pytest.mark.parametrize("change,words", [
    ({"admin_key": "short"}, "weak"), ({"admin_key": "smoke-admin"}, "weak"), ({"db_path": ":memory:"}, "persistent"),
    ({"public_url": "http://memory.example.com"}, "https"), ({"public_url": "https://localhost"}, "localhost"),
    ({"rate_limit": 0}, "rate limits"), ({"auth_fail_limit": 0}, "rate limits"),
])
def test_each_unsafe_production_setting_is_an_error(change, words):
    errors, _ = preflight.check(Settings(**{**GOOD, **change}))
    assert any(words in e for e in errors), errors


def test_missing_optional_settings_are_warnings_not_errors():
    errors, warnings = preflight.check(Settings(**{**GOOD, "trust_proxy": False, "secret_key": "", "embed_cache": "", "admin_key": ""}))
    assert errors == [] and len(warnings) == 4


def test_the_server_refuses_to_start_in_production_with_an_unsafe_setup(db):
    with pytest.raises(SystemExit) as e:
        create_app(Settings(**{**GOOD, "admin_key": "weak"}), db, RuleExtractor(), None)
    assert "refuses to start" in str(e.value) and "weak" in str(e.value)
    create_app(Settings(**GOOD), db, RuleExtractor(), None)                                     # a safe one starts
    create_app(Settings(db_path=":memory:", embeddings="none", admin_key="x", env=""), db, RuleExtractor(), None)  # no check outside production


# ---- the database under load ---------------------------------------------------------------------------------
def test_a_file_database_uses_write_ahead_logging_and_a_busy_timeout(tmp_path):
    d = Database(str(tmp_path / "x.db"))
    assert d.query("PRAGMA journal_mode")[0][0] == "wal" and d.query("PRAGMA busy_timeout")[0][0] == 5000
    d.close()
    assert Database(":memory:").query("PRAGMA journal_mode")[0][0] == "memory"


def test_many_threads_writing_at_once_do_not_hit_database_is_locked(tmp_path):
    d = Database(str(tmp_path / "x.db"))
    tid, _ = d.create_tenant("t")
    svc = MemoryService(d, RuleExtractor(), Settings(db_path=":memory:", embeddings="none"), None)
    errors = []

    def work(n):
        try:
            for i in range(15):
                svc.add_document(tid, "default", f"Doc {n}-{i}", f"note {n} {i} about coffee")
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [] and len(svc.list_documents(tid, "default")) == 120
    d.close()


# ---- backups -------------------------------------------------------------------------------------------------------
def test_a_backup_is_a_complete_consistent_copy(tmp_path):
    src = tmp_path / "live.db"
    d = Database(str(src))
    tid, key = d.create_tenant("t")
    svc = MemoryService(d, RuleExtractor(), Settings(db_path=":memory:", embeddings="none"), None)
    svc.add_memory_text(tid, "default", "I live in Pune.")
    out = backup_database(str(src), str(tmp_path / "bk"))
    assert out.name.startswith("smem-") and out.suffix == ".db" and not list((tmp_path / "bk").glob("*.partial"))
    restored = Database(str(out))
    assert restored.tenant_for_key(key) == tid
    assert [r["text"] for r in restored.query("SELECT text FROM memories")] == ["Lives in Pune."]
    d.close()
    restored.close()


def test_backups_keep_only_the_newest_and_never_touch_other_files(tmp_path, monkeypatch):
    src = tmp_path / "live.db"
    Database(str(src)).close()
    bk = tmp_path / "bk"
    bk.mkdir()
    (bk / "notes.txt").write_text("mine")
    (bk / "smem-20200101-000000.db").write_bytes(b"old")
    (bk / "smem-20200102-000000.db").write_bytes(b"old")
    import smem.backup as b

    stamps = iter(["smem-20300101-000001.db", "smem-20300101-000002.db"])
    monkeypatch.setattr(b.time, "strftime", lambda fmt: next(stamps))
    backup_database(str(src), str(bk), keep=2)
    backup_database(str(src), str(bk), keep=2)
    assert sorted(p.name for p in bk.iterdir()) == ["notes.txt", "smem-20300101-000001.db", "smem-20300101-000002.db"]


def test_a_backup_works_when_nothing_has_the_database_open_and_leaves_one_file_per_backup(tmp_path):
    src = tmp_path / "live.db"
    d = Database(str(src))
    tid, key = d.create_tenant("t")
    d.close()  # the server is stopped: no -wal or -shm files exist
    out = backup_database(str(src), str(tmp_path / "bk"))
    assert [p.name for p in (tmp_path / "bk").iterdir()] == [out.name]
    r = Database(str(out))
    assert r.tenant_for_key(key) == tid and r.query("PRAGMA journal_mode")[0][0] in ("delete", "wal")
    r.close()


def test_a_backup_taken_while_the_server_is_writing_is_still_consistent(tmp_path):
    src = tmp_path / "live.db"
    d = Database(str(src))
    tid, _ = d.create_tenant("t")
    svc = MemoryService(d, RuleExtractor(), Settings(db_path=":memory:", embeddings="none"), None)
    stop = threading.Event()

    def writer():
        i = 0
        while not stop.is_set():
            svc.add_document(tid, "default", f"d{i}", f"note {i} about coffee")
            i += 1

    t = threading.Thread(target=writer)
    t.start()
    try:
        outs = [backup_database(str(src), str(tmp_path / "bk"), keep=50) for _ in range(1)]
    finally:
        stop.set()
        t.join()
    c = sqlite3.connect(outs[0])
    assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    docs = c.execute("SELECT count(*) FROM documents").fetchone()[0]
    chunks = c.execute("SELECT count(*) FROM chunks").fetchone()[0]
    assert docs == chunks  # every stored document has its one passage: no half-written document in the copy
    c.close()
    d.close()


def test_a_backup_is_one_self_contained_file_that_does_not_depend_on_side_files(tmp_path):
    """Copy ONLY the .db file somewhere else: it must hold every row and must not be in write-ahead mode.
    (A copy still in WAL mode keeps its newest pages in a -wal file, and loses them if that file is not kept.)"""
    import shutil

    src = tmp_path / "live.db"
    d = Database(str(src))
    tid, key = d.create_tenant("t")
    svc = MemoryService(d, RuleExtractor(), Settings(db_path=":memory:", embeddings="none"), None)
    for i in range(20):
        svc.add_document(tid, "default", f"Doc {i}", f"note {i} about coffee")
    out = backup_database(str(src), str(tmp_path / "bk"))
    lone = tmp_path / "elsewhere" / "restored.db"
    lone.parent.mkdir()
    shutil.copy(out, lone)  # nothing else comes along
    header = lone.read_bytes()[:100]
    assert header[18] == 1 and header[19] == 1, "the copy is still in write-ahead mode"
    c = sqlite3.connect(lone)
    assert c.execute("SELECT count(*) FROM documents").fetchone()[0] == 20
    assert c.execute("SELECT count(*) FROM tenants WHERE id=?", (tid,)).fetchone()[0] == 1
    c.close()
    d.close()


def test_backup_errors_are_clear(tmp_path):
    with pytest.raises(BackupError, match="no database file"):
        backup_database(str(tmp_path / "missing.db"), str(tmp_path / "bk"))
    with pytest.raises(BackupError, match="no database file"):
        backup_database(":memory:", str(tmp_path / "bk"))
    src = tmp_path / "live.db"
    Database(str(src)).close()
    with pytest.raises(BackupError, match="at least 1"):
        backup_database(str(src), str(tmp_path / "bk"), keep=0)
