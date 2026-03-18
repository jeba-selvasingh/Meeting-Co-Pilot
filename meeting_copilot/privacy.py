from __future__ import annotations

import re
from typing import Pattern

_PATTERNS: list[tuple[str, Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
]


def redact(text: str) -> tuple[str, list[str]]:
    """Replace PII matches with [REDACTED:TYPE]. Returns (cleaned_text, types_found)."""
    types_found: list[str] = []
    for label, pattern in _PATTERNS:
        if pattern.search(text):
            types_found.append(label)
            text = pattern.sub(f"[REDACTED:{label}]", text)
    return text, types_found


def has_pii(text: str) -> bool:
    """Return True if any PII pattern matches in text."""
    return any(pattern.search(text) for _, pattern in _PATTERNS)
