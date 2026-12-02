"""Settings, read from environment variables. Every setting has a safe default."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    db_path: str = os.environ.get("SMEM_DB", "smem.db")
    # Fact extraction. With no model configured, the rule-based extractor is used.
    # Option A, Claude:   ANTHROPIC_API_KEY (and optionally SMEM_MODEL)
    # Option B, any OpenAI-compatible service (Groq, Gemini, OpenAI, ...):
    #   SMEM_LLM_PROVIDER=groq|gemini|openai, SMEM_LLM_API_KEY, SMEM_LLM_MODEL
    #   (SMEM_LLM_BASE_URL only for a service that has no preset)
    anthropic_api_key: str = os.environ.get("ANTHROPIC_API_KEY", "")
    anthropic_model: str = os.environ.get("SMEM_MODEL", "claude-sonnet-5-5")
    llm_provider: str = os.environ.get("SMEM_LLM_PROVIDER", "").strip().lower()
    llm_api_key: str = os.environ.get("SMEM_LLM_API_KEY", "")
    llm_base_url: str = os.environ.get("SMEM_LLM_BASE_URL", "")
    llm_model: str = os.environ.get("SMEM_LLM_MODEL", "")
    llm_timeout: float = float(os.environ.get("SMEM_LLM_TIMEOUT", "45"))
    # Admin key that may create tenants. Leave empty to disable the admin endpoint.
    admin_key: str = os.environ.get("SMEM_ADMIN_KEY", "")
    chunk_words: int = int(os.environ.get("SMEM_CHUNK_WORDS", "180"))
    chunk_overlap: int = int(os.environ.get("SMEM_CHUNK_OVERLAP", "30"))
    max_upload_bytes: int = int(os.environ.get("SMEM_MAX_UPLOAD", str(10 * 1024 * 1024)))
    # A "dynamic" fact (recent activity) stops showing in the profile after this many days.
    dynamic_days: int = int(os.environ.get("SMEM_DYNAMIC_DAYS", "30"))


def get_settings() -> Settings:
    return Settings()
