"""Manual chunker for UG1399/UG902-style official documents."""

from __future__ import annotations

import re

from src.kb_ingest.enrichers.metadata_enricher import estimate_tokens, extract_entities, extract_tags
from src.kb_ingest.loaders.pdf_loader import LoadedDocument
from src.kb_ingest.schemas import ChunkRecord, stable_id


HEADING_RE = re.compile(r"^(#{1,4}\s+.+|(?:Chapter|Section)\s+\d+.*|\d+(?:\.\d+){0,4}\s+.+)$", re.IGNORECASE)


def _split_page_sections(text: str) -> list[tuple[list[str], str]]:
    heading_path: list[str] = []
    sections: list[tuple[list[str], str]] = []
    current: list[str] = []
    for line in text.splitlines():
        clean = line.strip()
        if clean and HEADING_RE.match(clean) and len(clean) < 180:
            if current:
                sections.append((heading_path[:], "\n".join(current).strip()))
                current = []
            heading_path = [clean]
        current.append(line)
    if current:
        sections.append((heading_path[:], "\n".join(current).strip()))
    return [(h, body) for h, body in sections if body.strip()]


def chunk_manual(doc: LoadedDocument, doc_id: str, max_chars: int = 3200) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    for page in doc.pages:
        for section_idx, (heading_path, body) in enumerate(_split_page_sections(page.text)):
            parts = [body[i:i + max_chars] for i in range(0, len(body), max_chars)] or [body]
            parent_id: str | None = None
            for part_idx, part in enumerate(parts):
                tags = extract_tags(part)
                evidence = "official_example" if "```" in part or "#pragma" in part else "official_rule"
                chunk_id = stable_id("chunk", doc_id, page.page, section_idx, part_idx, part[:120])
                chunks.append(ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    doc_type="manual",
                    text=part.strip(),
                    heading_path=heading_path,
                    page_start=page.page,
                    page_end=page.page,
                    section_id=f"p{page.page}_s{section_idx}",
                    token_count=estimate_tokens(part),
                    evidence_level=evidence,
                    entities=extract_entities(part),
                    tags=tags,
                    parent_chunk_id=parent_id,
                    source_locator={"source_path": doc.path, "page_start": page.page, "section": section_idx},
                ))
                parent_id = parent_id or chunk_id
    return chunks

