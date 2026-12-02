"""Embeddings: turn text into vectors so search can match meaning, not only words.

Three embedders share one interface:
  * FastEmbedEmbedder   - a small model that runs on your own machine (no key, no per-use cost).
  * OpenAICompatEmbedder - any service with an OpenAI-style /embeddings endpoint (Gemini, OpenAI, ...).
  * HashEmbedder        - no model at all: hashed words. Not semantic; used for tests and as a plain fallback.

All vectors are normalised, so the dot product of two vectors is their cosine similarity.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import Protocol

import httpx
import numpy as np

from .config import Settings
from .extract import OPENAI_COMPAT_PRESETS
from .text import tokenize

log = logging.getLogger(__name__)

LOCAL_DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    name: str                       # stored with every vector; vectors from a different name are never compared
    default_min_similarity: float   # matches below this are ignored (model specific)

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


class HashEmbedder:
    """Hashed bag of words and word pairs. Same words give a similar vector; it does not understand meaning."""

    default_min_similarity = 0.0

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = f"hash:{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            for tok in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]:
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _normalise(out)


class FastEmbedEmbedder:
    """A small model that runs locally through the fastembed library. Downloaded once, on first use."""

    default_min_similarity = 0.45  # measured for bge-small: related text scores about 0.5+, unrelated about 0.4

    def __init__(self, model: str = LOCAL_DEFAULT_MODEL, cache_dir: str | None = None):
        self.model_name = model
        self.cache_dir = cache_dir or None
        self.name = f"fastembed:{model}"
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    from fastembed import TextEmbedding
                except ImportError as exc:
                    raise EmbeddingError("the 'fastembed' package is not installed") from exc
                try:
                    self._model = TextEmbedding(self.model_name, cache_dir=self.cache_dir) if self.cache_dir else TextEmbedding(self.model_name)
                except Exception as exc:  # noqa: BLE001 - download or model errors come in many types
                    raise EmbeddingError(f"could not load the model: {exc.__class__.__name__}") from exc
            return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        model = self._load()
        try:
            return _normalise(np.array(list(model.embed(texts)), dtype=np.float32))
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"embedding failed: {exc.__class__.__name__}") from exc


class OpenAICompatEmbedder:
    """An OpenAI-style /embeddings endpoint (Gemini and OpenAI both offer one)."""

    default_min_similarity = 0.0

    def __init__(self, api_key: str, base_url: str, model: str, timeout: float = 45.0, client: httpx.Client | None = None, batch: int = 64):
        self.api_key, self.base_url, self.model, self.timeout, self.batch = api_key, base_url.rstrip("/"), model, timeout, batch
        self.name = f"api:{model}"
        self._client = client

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        client = self._client or httpx.Client(timeout=self.timeout)
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            part = texts[i : i + self.batch]
            try:
                r = client.post(f"{self.base_url}/embeddings", headers={"Authorization": f"Bearer {self.api_key}"},
                                json={"model": self.model, "input": part})
                r.raise_for_status()
                data = sorted(r.json()["data"], key=lambda d: d.get("index", 0))
                vecs = [d["embedding"] for d in data]
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                raise EmbeddingError(f"embedding call failed: {exc.__class__.__name__}") from exc
            if len(vecs) != len(part):
                raise EmbeddingError("the service returned the wrong number of vectors")
            vectors.extend(vecs)
        return _normalise(np.array(vectors, dtype=np.float32))


def build_embedder(s: Settings) -> Embedder | None:
    """Choose from settings. None means keyword search only.

    SMEM_EMBEDDINGS = auto (default: local model if the library is installed) | local | api | none
    """
    mode = (s.embeddings or "auto").lower()
    if mode == "none":
        return None
    if mode == "api":
        provider = s.embed_provider
        base = s.embed_base_url or OPENAI_COMPAT_PRESETS.get(provider, "")
        if not base:
            raise ValueError("SMEM_EMBEDDINGS=api needs SMEM_EMBED_PROVIDER (gemini or openai) or SMEM_EMBED_BASE_URL")
        if not s.embed_api_key:
            raise ValueError("SMEM_EMBEDDINGS=api needs SMEM_EMBED_API_KEY")
        if not s.embed_model:
            raise ValueError("SMEM_EMBEDDINGS=api needs SMEM_EMBED_MODEL (model names change, so there is no default)")
        return OpenAICompatEmbedder(s.embed_api_key, base, s.embed_model, s.llm_timeout)
    if mode == "local":
        return FastEmbedEmbedder(s.embed_model or LOCAL_DEFAULT_MODEL, s.embed_cache)
    if mode == "auto":
        try:
            import fastembed  # noqa: F401
        except ImportError:
            return None
        return FastEmbedEmbedder(s.embed_model or LOCAL_DEFAULT_MODEL, s.embed_cache)
    raise ValueError("SMEM_EMBEDDINGS must be auto, local, api or none")
