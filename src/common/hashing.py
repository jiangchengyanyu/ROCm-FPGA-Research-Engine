"""Stable hashing helpers."""

from __future__ import annotations

import hashlib


def sha1_text(text: str, length: int = 12) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return digest[:length]

