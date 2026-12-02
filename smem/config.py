"""Settings, read from environment variables. Every setting has a safe default."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    db_path: str = field(default_factory=lambda: os.environ.get("SMEM_DB", "smem.db"))
    # Fact extraction. With no model configured, the rule-based extractor is used.
    # Option A, Claude:   ANTHROPIC_API_KEY (and optionally SMEM_MODEL)
    # Option B, any OpenAI-compatible service (Groq, Gemini, OpenAI, ...):
    #   SMEM_LLM_PROVIDER=groq|gemini|openai, SMEM_LLM_API_KEY, SMEM_LLM_MODEL
    #   (SMEM_LLM_BASE_URL only for a service that has no preset)
    anthropic_api_key: str = field(default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY", ""))
    anthropic_model: str = field(default_factory=lambda: os.environ.get("SMEM_MODEL", "claude-sonnet-5-5"))
    llm_provider: str = field(default_factory=lambda: os.environ.get("SMEM_LLM_PROVIDER", "").strip().lower())
    llm_api_key: str = field(default_factory=lambda: os.environ.get("SMEM_LLM_API_KEY", ""))
    llm_base_url: str = field(default_factory=lambda: os.environ.get("SMEM_LLM_BASE_URL", ""))
    llm_model: str = field(default_factory=lambda: os.environ.get("SMEM_LLM_MODEL", ""))
    llm_timeout: float = field(default_factory=lambda: float(os.environ.get("SMEM_LLM_TIMEOUT", "45")))
    # Meaning-based search. auto = local model if the fastembed library is installed; local | api | none.
    #   api: SMEM_EMBED_PROVIDER=gemini|openai (or SMEM_EMBED_BASE_URL), SMEM_EMBED_API_KEY, SMEM_EMBED_MODEL
    embeddings: str = field(default_factory=lambda: os.environ.get("SMEM_EMBEDDINGS", "auto").strip().lower())
    embed_provider: str = field(default_factory=lambda: os.environ.get("SMEM_EMBED_PROVIDER", "").strip().lower())
    embed_api_key: str = field(default_factory=lambda: os.environ.get("SMEM_EMBED_API_KEY", ""))
    embed_base_url: str = field(default_factory=lambda: os.environ.get("SMEM_EMBED_BASE_URL", ""))
    embed_model: str = field(default_factory=lambda: os.environ.get("SMEM_EMBED_MODEL", ""))
    # Matches with a similarity below this are ignored. Empty = the embedder's own default.
    min_similarity: str = field(default_factory=lambda: os.environ.get("SMEM_MIN_SIMILARITY", ""))
    # Key that encrypts connector tokens (GitHub, Notion, ...) in the database. Make one with:
    #   python -c "from smem.secrets import generate_key; print(generate_key())"
    # Without it, connectors that need a token cannot be created.
    secret_key: str = field(default_factory=lambda: os.environ.get("SMEM_SECRET_KEY", ""))
    # The hosted MCP server (served at /mcp by the same process). Off by default.
    #   SMEM_MCP_HTTP=1, and SMEM_PUBLIC_URL = the address people reach this server at, for example https://memory.example.com
    mcp_http: bool = field(default_factory=lambda: os.environ.get("SMEM_MCP_HTTP", "").strip().lower() in ("1", "true", "yes"))
    public_url: str = field(default_factory=lambda: os.environ.get("SMEM_PUBLIC_URL", "http://localhost:8000").strip())
    # The one memory space the hosted tools use when a tool is not given one (ChatGPT's `search` and `fetch` cannot choose).
    mcp_namespace: str = field(default_factory=lambda: os.environ.get("SMEM_MCP_NAMESPACE", "default").strip())
    # Running for real users. "production" makes the server refuse to start with an unsafe setup (see smem/preflight.py).
    env: str = field(default_factory=lambda: os.environ.get("SMEM_ENV", "").strip().lower())
    # Rate limits, per minute. Held in memory, so they apply per process: run one worker (see DEPLOY.md).
    rate_limit: int = field(default_factory=lambda: int(os.environ.get("SMEM_RATE_LIMIT", "120")))  # per customer key
    rate_limit_ip: int = field(default_factory=lambda: int(os.environ.get("SMEM_RATE_LIMIT_IP", "600")))  # per address, whatever keys it sends
    auth_fail_limit: int = field(default_factory=lambda: int(os.environ.get("SMEM_AUTH_FAIL_LIMIT", "20")))  # refused requests per address, then it is blocked for a minute
    oauth_register_limit: int = field(default_factory=lambda: int(os.environ.get("SMEM_OAUTH_REGISTER_LIMIT", "20")))  # app registrations per address per minute
    admin_rate_limit: int = field(default_factory=lambda: int(os.environ.get("SMEM_ADMIN_RATE_LIMIT", "10")))  # admin requests per address
    # Only when a trusted proxy (the hosting platform) sets X-Forwarded-For: use its address as the caller's address.
    trust_proxy: bool = field(default_factory=lambda: os.environ.get("SMEM_TRUST_PROXY", "").strip().lower() in ("1", "true", "yes"))
    embed_cache: str = field(default_factory=lambda: os.environ.get("SMEM_EMBED_CACHE", ""))  # a folder to keep the downloaded embedding model in
    # Admin key that may create tenants. Leave empty to disable the admin endpoint.
    admin_key: str = field(default_factory=lambda: os.environ.get("SMEM_ADMIN_KEY", ""))
    chunk_words: int = field(default_factory=lambda: int(os.environ.get("SMEM_CHUNK_WORDS", "180")))
    chunk_overlap: int = field(default_factory=lambda: int(os.environ.get("SMEM_CHUNK_OVERLAP", "30")))
    max_upload_bytes: int = field(default_factory=lambda: int(os.environ.get("SMEM_MAX_UPLOAD", str(10 * 1024 * 1024))))
    # A "dynamic" fact (recent activity) stops showing in the profile after this many days.
    dynamic_days: int = field(default_factory=lambda: int(os.environ.get("SMEM_DYNAMIC_DAYS", "30")))


def get_settings() -> Settings:
    return Settings()
