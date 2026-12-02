"""BM25 ranking in pure Python. Used for both document chunks and memories."""

from __future__ import annotations

import math
from collections import Counter

from .text import tokenize


def bm25_rank(query: str, docs: list[tuple[int, str]], k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
    """Rank `docs` (id, text) against `query`. Returns (id, score) for documents with a score above zero."""
    q_terms = list(dict.fromkeys(tokenize(query)))
    if not q_terms or not docs:
        return []
    tokenised = [(i, tokenize(t)) for i, t in docs]
    n = len(tokenised)
    avg_len = (sum(len(t) for _, t in tokenised) / n) or 1.0
    df: Counter[str] = Counter()
    for _, toks in tokenised:
        for term in set(toks) & set(q_terms):
            df[term] += 1
    scored: list[tuple[int, float]] = []
    for doc_id, toks in tokenised:
        if not toks:
            continue
        tf = Counter(toks)
        score = 0.0
        for term in q_terms:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            freq = tf[term]
            score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * len(toks) / avg_len))
        if score > 0:
            scored.append((doc_id, score))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored
