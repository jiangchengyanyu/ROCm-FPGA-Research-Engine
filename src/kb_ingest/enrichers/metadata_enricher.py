"""Keyword, entity, and metadata enrichment."""

from __future__ import annotations

import re
from pathlib import Path


TAG_PATTERNS = {
    "PIPELINE": r"\bPIPELINE\b|initiation interval|\bII\b",
    "UNROLL": r"\bUNROLL\b",
    "ARRAY_PARTITION": r"\bARRAY_PARTITION\b|array partition",
    "DATAFLOW": r"\bDATAFLOW\b",
    "INTERFACE": r"\bINTERFACE\b",
    "m_axi": r"\bm_axi\b",
    "axis": r"\baxis\b",
    "s_axilite": r"\bs_axilite\b",
    "ap_uint": r"\bap_uint\b|\bap_int\b",
    "hls_stream": r"hls::stream|hls_stream",
    "BRAM": r"\bBRAM\b",
    "URAM": r"\bURAM\b",
    "quantization": r"quantization|quantized|mixed precision|binarized|ternary",
    "systolic_array": r"systolic",
    "transformer": r"transformer|attention|ViT|BERT|LLM",
    "cnn": r"\bCNN\b|ResNet|convolution",
    "sparse": r"sparse|pruning",
}


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 4))


def extract_tags(text: str) -> list[str]:
    tags: list[str] = []
    for tag, pattern in TAG_PATTERNS.items():
        if re.search(pattern, text, flags=re.IGNORECASE):
            tags.append(tag)
    return sorted(set(tags))


def extract_entities(text: str) -> list[str]:
    entities = set(extract_tags(text))
    for match in re.finditer(r"\b[A-Z][A-Za-z0-9_:+-]{2,}\b", text):
        val = match.group(0)
        if len(val) <= 40:
            entities.add(val)
    return sorted(entities)[:40]


def year_from_text_or_name(text: str, path: str | Path) -> int | None:
    for candidate in [Path(path).name, text[:2000]]:
        match = re.search(r"(19|20)\d{2}", candidate)
        if match:
            return int(match.group(0))
    return None


def title_from_text(text: str, fallback: str) -> str:
    for line in text.splitlines()[:30]:
        clean = line.strip().strip("#").strip()
        if 8 <= len(clean) <= 240 and not clean.lower().startswith(("abstract", "introduction", "http")):
            return clean
    return fallback

