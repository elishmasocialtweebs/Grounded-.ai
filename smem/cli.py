"""The `smem` command.

    smem serve                  run the server (settings come from SMEM_* environment variables)
    smem create-key NAME        create a customer and print its key ONCE (works on the database file directly)
    smem backup [DIR] [KEEP]    back up the database
    smem mcp                    run the MCP server for Claude Desktop / Claude Code (needs SMEM_URL and SMEM_API_KEY)
    smem version
"""

from __future__ import annotations

import argparse
import sys

from . import __version__


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    # One worker on purpose: rate limits are counted in memory (see DEPLOY.md).
    uvicorn.run("smem.main:app", host=args.host, port=args.port, workers=1, proxy_headers=args.proxy_headers,
                forwarded_allow_ips="*" if args.proxy_headers else None, log_level=args.log_level)
    return 0


def _create_key(args: argparse.Namespace) -> int:
    from .config import get_settings
    from .db import Database

    name = args.name.strip()
    if not name or len(name) > 120:
        print("smem: the name must be 1 to 120 characters", file=sys.stderr)
        return 2
    db = Database(get_settings().db_path)
    tid, key = db.create_tenant(name)
    db.close()
    print(f"customer {tid} ({name}) created. Key (shown once, keep it safe):\n{key}")
    return 0


def _backup(args: argparse.Namespace) -> int:
    from .backup import BackupError, backup_database
    from .config import get_settings

    try:
        path = backup_database(get_settings().db_path, args.dest, args.keep)
    except BackupError as exc:
        print(f"smem: backup failed: {exc}", file=sys.stderr)
        return 1
    print(f"backup written: {path} ({path.stat().st_size} bytes)")
    return 0


def _mcp(_args: argparse.Namespace) -> int:
    from .mcp_server import main as run

    run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="smem", description="smem: a self-hosted memory layer for AI apps.")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="run the server")
    s.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1; use 0.0.0.0 to accept outside connections)")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--proxy-headers", action="store_true", help="trust X-Forwarded-For from a hosting proxy (also set SMEM_TRUST_PROXY=1)")
    s.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug"])
    s.set_defaults(fn=_serve)
    k = sub.add_parser("create-key", help="create a customer and print its key once")
    k.add_argument("name")
    k.set_defaults(fn=_create_key)
    b = sub.add_parser("backup", help="back up the database")
    b.add_argument("dest", nargs="?", default="backups")
    b.add_argument("keep", nargs="?", type=int, default=14)
    b.set_defaults(fn=_backup)
    m = sub.add_parser("mcp", help="run the MCP server over stdio")
    m.set_defaults(fn=_mcp)
    v = sub.add_parser("version", help="print the version")
    v.set_defaults(fn=lambda _a: print(__version__) or 0)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
