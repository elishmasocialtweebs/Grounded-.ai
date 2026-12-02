"""The `smem` command and the package metadata."""

import sqlite3

import pytest

from smem import __version__
from smem.cli import build_parser, main
from smem.db import Database


def run(capsys, *argv):
    with pytest.raises(SystemExit) as e:
        main(list(argv))
    out = capsys.readouterr()
    return e.value.code, out.out, out.err


def test_version(capsys):
    code, out, _ = run(capsys, "version")
    assert code == 0 and out.strip() == __version__


def test_create_key_makes_a_working_customer_and_shows_the_key_once(tmp_path, monkeypatch, capsys):
    db_file = tmp_path / "k.db"
    monkeypatch.setenv("SMEM_DB", str(db_file))
    code, out, _ = run(capsys, "create-key", "My App")
    key = out.strip().splitlines()[-1]
    assert code == 0 and key.startswith("sm_") and "My App" in out
    d = Database(str(db_file))
    assert d.tenant_for_key(key) == 1
    stored = sqlite3.connect(db_file).execute("SELECT key_hash, prefix FROM api_keys").fetchone()
    assert key not in stored[0] and stored[1] == key[:8]                       # only a hash is kept
    d.close()
    code2, out2, _ = run(capsys, "create-key", "Second")
    assert code2 == 0 and out2.strip().splitlines()[-1] != key


@pytest.mark.parametrize("name", ["", "   ", "x" * 121])
def test_create_key_rejects_bad_names(tmp_path, monkeypatch, capsys, name):
    monkeypatch.setenv("SMEM_DB", str(tmp_path / "k.db"))
    code, _, err = run(capsys, "create-key", name)
    assert code == 2 and "name" in err
    assert not (tmp_path / "k.db").exists() or Database(str(tmp_path / "k.db")).query("SELECT count(*) n FROM tenants")[0]["n"] == 0


def test_backup_command_writes_a_backup_and_reports_clear_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SMEM_DB", str(tmp_path / "live.db"))
    Database(str(tmp_path / "live.db")).close()
    code, out, _ = run(capsys, "backup", str(tmp_path / "bk"), "3")
    assert code == 0 and "backup written" in out and len(list((tmp_path / "bk").glob("smem-*.db"))) == 1
    monkeypatch.setenv("SMEM_DB", str(tmp_path / "missing.db"))
    code, _, err = run(capsys, "backup", str(tmp_path / "bk2"))
    assert code == 1 and "no database file" in err


def test_unknown_or_missing_commands_are_refused(capsys):
    assert run(capsys, "nonsense")[0] == 2
    assert run(capsys)[0] == 2


def test_serve_passes_the_choices_to_the_server_and_runs_one_worker(monkeypatch):
    import uvicorn

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    with pytest.raises(SystemExit):
        main(["serve", "--host", "0.0.0.0", "--port", "9100", "--proxy-headers"])
    assert seen["app"] == "smem.main:app" and seen["host"] == "0.0.0.0" and seen["port"] == 9100 and seen["workers"] == 1
    assert seen["proxy_headers"] is True and seen["forwarded_allow_ips"] == "*"
    with pytest.raises(SystemExit):
        main(["serve"])
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8000 and seen["forwarded_allow_ips"] is None  # safe by default: local only


def test_every_command_has_help():
    p = build_parser()
    for cmd in ("serve", "create-key", "backup", "mcp", "version"):
        with pytest.raises(SystemExit) as e:
            p.parse_args([cmd, "--help"])
        assert e.value.code == 0


def test_the_license_file_matches_what_the_package_files_declare():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    text = (root / "LICENSE").read_text()
    meta = (root / "pyproject.toml").read_text()
    assert text.startswith("MIT License") and 'license = "MIT"' in meta and 'license-files = ["LICENSE"]' in meta
    assert re.search(r"Copyright \(c\) 2026 Elishma Talkar", text)
    assert (root / "packaging" / "npm" / "LICENSE").read_text() == text
    assert "MIT" in (root / "packaging" / "homebrew" / "smem.rb").read_text()
