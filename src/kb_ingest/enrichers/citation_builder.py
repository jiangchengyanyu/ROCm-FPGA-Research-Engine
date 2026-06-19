"""Citation helpers for processed chunks."""

from __future__ import annotations

from src.kb_ingest.schemas import ChunkRecord


def build_citation(chunk: ChunkRecord) -> str:
    locator = chunk.source_locator
    source = locator.get("source_path") or chunk.doc_id
    page = locator.get("page_start") or chunk.page_start
    return f"{source}" + (f":page {page}" if page else "")
