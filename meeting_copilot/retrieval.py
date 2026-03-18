from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+")

_RECENCY_HALF_LIFE = 300.0  # 5-minute half-life in seconds


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_PATTERN.findall(text)]


def embed_text(text: str, dimensions: int = 64) -> list[float]:
    vec = [0.0] * dimensions
    for token in tokenize(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = digest[0] % dimensions
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


@dataclass
class IndexedDocument:
    doc_id: str
    text: str
    metadata: dict[str, Any]
    embedding: list[float]
    tokens: list[str]


class HybridRetriever:
    def __init__(self) -> None:
        self._documents: list[IndexedDocument] = []
        self._doc_freq: dict[str, int] = {}

    @property
    def documents(self) -> list[IndexedDocument]:
        return list(self._documents)

    def add_document(self, doc_id: str, text: str, metadata: dict[str, Any] | None = None) -> None:
        metadata = metadata or {}
        tokens = tokenize(text)
        embedding = embed_text(text)
        self._documents.append(IndexedDocument(doc_id=doc_id, text=text, metadata=metadata, embedding=embedding, tokens=tokens))
        for term in set(tokens):
            self._doc_freq[term] = self._doc_freq.get(term, 0) + 1

    def add_documents(self, rows: list[tuple[str, str, dict[str, Any] | None]]) -> None:
        for doc_id, text, metadata in rows:
            self.add_document(doc_id, text, metadata)

    def _bm25_like_score(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        if not query_tokens or not doc_tokens:
            return 0.0
        score = 0.0
        doc_len = len(doc_tokens)
        avg_doc_len = sum(len(d.tokens) for d in self._documents) / max(len(self._documents), 1)
        k1 = 1.2
        b = 0.75
        for term in query_tokens:
            tf = doc_tokens.count(term)
            if tf == 0:
                continue
            df = self._doc_freq.get(term, 0)
            idf = math.log((len(self._documents) - df + 0.5) / (df + 0.5) + 1.0)
            numer = tf * (k1 + 1)
            denom = tf + k1 * (1 - b + b * (doc_len / max(avg_doc_len, 1e-6)))
            score += idf * (numer / max(denom, 1e-6))
        return score

    def _recency_score(self, doc: IndexedDocument, now_ts: float | None) -> float:
        if now_ts is None:
            return 0.0
        ts = doc.metadata.get("ts")
        if ts is None:
            return 0.0
        age_seconds = max(0.0, now_ts - float(ts))
        return math.exp(-math.log(2) * age_seconds / _RECENCY_HALF_LIFE)

    def query(self, text: str, top_k: int = 5, now_ts: float | None = None) -> list[IndexedDocument]:
        if not self._documents:
            return []
        query_embedding = embed_text(text)
        query_tokens = tokenize(text)
        ranked: list[tuple[float, IndexedDocument]] = []
        for doc in self._documents:
            vector_score = cosine_similarity(query_embedding, doc.embedding)
            lexical_score = self._bm25_like_score(query_tokens, doc.tokens)
            recency = self._recency_score(doc, now_ts)
            combined = 0.50 * vector_score + 0.35 * lexical_score + 0.15 * recency
            ranked.append((combined, doc))
        ranked.sort(key=lambda row: row[0], reverse=True)
        return [doc for _, doc in ranked[:top_k]]
