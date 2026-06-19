"""JSON BM25-style lexical index for local retrieval smoke tests."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_:+-]*|\d+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def build_bm25_index(chunks: list[dict[str, Any]], output_dir: str | Path) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = []
    for chunk in chunks:
        tokens = tokenize(chunk.get("text", ""))
        docs.append({
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "doc_type": chunk["doc_type"],
            "tokens": dict(Counter(tokens)),
            "tags": chunk.get("tags", []),
            "evidence_level": chunk.get("evidence_level"),
        })
    payload = {"documents": docs}
    (out_dir / "bm25_index.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def search_bm25(index: dict[str, Any], query: str, top_k: int = 10, doc_types: set[str] | None = None) -> list[tuple[str, float]]:
    q_tokens = tokenize(query)
    scored = []
    for doc in index.get("documents", []):
        if doc_types and doc.get("doc_type") not in doc_types:
            continue
        tf = doc.get("tokens", {})
        score = sum(float(tf.get(tok, 0)) for tok in q_tokens)
        score += sum(1.5 for tag in doc.get("tags", []) if tag.lower() in q_tokens)
        if score > 0:
            scored.append((doc["chunk_id"], score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]

