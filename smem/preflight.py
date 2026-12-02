"""Start-up safety check. With SMEM_ENV=production the server refuses to start on an unsafe setup.

`errors` stop the start. `warnings` are printed and do not.
"""

from __future__ import annotations

from urllib.parse import urlparse

from .config import Settings

WEAK_ADMIN_KEYS = {"admin", "password", "secret", "changeme", "smoke-admin", "admin-secret", "pick-a-long-random-phrase"}
MIN_ADMIN_KEY = 24


def check(s: Settings) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if s.admin_key:
        if len(s.admin_key) < MIN_ADMIN_KEY or s.admin_key.lower() in WEAK_ADMIN_KEYS:
            errors.append(f"SMEM_ADMIN_KEY is weak: use at least {MIN_ADMIN_KEY} random characters (for example: openssl rand -hex 24)")
    else:
        warnings.append("SMEM_ADMIN_KEY is not set, so no customer keys can be created through the API")
    if s.db_path == ":memory:" or not s.db_path:
        errors.append("SMEM_DB must be a file on a persistent disk, not an in-memory database")
    if s.mcp_http:
        u = urlparse(s.public_url)
        if u.scheme != "https":
            errors.append("SMEM_PUBLIC_URL must be an https address when the hosted MCP server is on")
        if (u.hostname or "") in ("localhost", "127.0.0.1", "::1", ""):
            errors.append("SMEM_PUBLIC_URL must be the real public address, not localhost")
    if s.rate_limit <= 0 or s.rate_limit_ip <= 0 or s.auth_fail_limit <= 0:
        errors.append("rate limits must not be switched off in production (SMEM_RATE_LIMIT, SMEM_RATE_LIMIT_IP, SMEM_AUTH_FAIL_LIMIT)")
    if not s.trust_proxy:
        warnings.append("SMEM_TRUST_PROXY is off: behind a hosting platform every caller will look like the platform's address, "
                        "so the per-address limits would be shared. Turn it on only if a trusted proxy sets X-Forwarded-For")
    if not s.secret_key:
        warnings.append("SMEM_SECRET_KEY is not set, so connectors that need a token (Notion, private GitHub) cannot be created")
    if s.embeddings in ("auto", "local") and not s.embed_cache:
        warnings.append("SMEM_EMBED_CACHE is not set: the embedding model is downloaded again after every restart")
    return errors, warnings
