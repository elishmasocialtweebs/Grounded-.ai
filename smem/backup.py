"""Back up the database.   python -m smem.backup [destination folder] [how many to keep]

Uses SQLite's own online backup, so the copy is consistent even while the server is running. The copy is checked with
SQLite's integrity check before it counts, and only old backups made by this tool are ever deleted.
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

PATTERN = re.compile(r"^smem-\d{8}-\d{6}\.db$")


class BackupError(RuntimeError):
    pass


def backup_database(source: str, dest_dir: str, keep: int = 14) -> Path:
    src = Path(source)
    if source == ":memory:" or not src.is_file():
        raise BackupError(f"no database file at {source!r}")
    if keep < 1:
        raise BackupError("keep must be at least 1")
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    name = time.strftime("smem-%Y%m%d-%H%M%S.db")
    target = dest / name
    if target.exists():
        raise BackupError(f"{target} already exists; wait a second and try again")
    tmp = dest / (name + ".partial")
    try:
        # closing(), not "with": a sqlite3 connection used as a context manager only commits, it does not close. An open
        # connection would leave -wal and -shm files behind, and could leave recent pages outside the copy.
        with closing(sqlite3.connect(f"file:{src}?mode=ro", uri=True)) as a, closing(sqlite3.connect(tmp)) as b:
            a.backup(b)
            b.execute("PRAGMA journal_mode = DELETE")  # fold everything into the one file
            ok = b.execute("PRAGMA integrity_check").fetchone()[0]
        if ok != "ok":
            raise BackupError(f"the copy failed SQLite's integrity check: {ok}")
        os.replace(tmp, target)
    finally:
        for leftover in (tmp, Path(str(tmp) + "-wal"), Path(str(tmp) + "-shm"), Path(str(tmp) + "-journal")):
            if leftover.exists():
                leftover.unlink()
    for old in sorted(p for p in dest.iterdir() if PATTERN.match(p.name))[:-keep]:
        old.unlink()
    return target


def main() -> None:
    from .config import get_settings

    dest = sys.argv[1] if len(sys.argv) > 1 else "backups"
    keep = int(sys.argv[2]) if len(sys.argv) > 2 else 14
    try:
        path = backup_database(get_settings().db_path, dest, keep)
    except BackupError as exc:
        sys.exit(f"backup failed: {exc}")
    print(f"backup written: {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
