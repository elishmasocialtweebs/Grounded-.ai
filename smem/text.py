"""Tokenising and chunking. Pure Python, no models."""

from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z0-9ऀ-ॿঀ-৿']+")
STOPWORDS = frozenset(
    "a an and are as at be but by for from has have he her his i if in into is it its me my of on or our "
    "she so than that the their them they this to was we were what when which who will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens, stop words removed. Keeps Devanagari and Bengali letters."""
    return [t for t in (w.lower().strip("'") for w in _WORD.findall(text or "")) if t and t not in STOPWORDS]


def chunk_text(text: str, words: int = 180, overlap: int = 30) -> list[str]:
    """Split text into overlapping windows of about `words` words, breaking on paragraphs first."""
    if words <= 0:
        raise ValueError("words must be positive")
    overlap = max(0, min(overlap, words - 1))
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    tokens: list[str] = []
    for p in paragraphs:
        tokens.extend(p.split())
    if not tokens:
        return []
    chunks: list[str] = []
    step = words - overlap
    for start in range(0, len(tokens), step):
        window = tokens[start : start + words]
        if window:
            chunks.append(" ".join(window))
        if start + words >= len(tokens):
            break
    return chunks
