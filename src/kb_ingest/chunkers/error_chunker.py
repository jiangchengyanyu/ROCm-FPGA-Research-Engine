"""Error-pattern chunker."""

from __future__ import annotations

from src.kb_ingest.enrichers.metadata_enricher import estimate_tokens
from src.kb_ingest.schemas import ChunkRecord, ErrorPatternRecord, stable_id


def chunk_error_pattern(record: ErrorPatternRecord, doc_id: str) -> ChunkRecord:
    text = (
        f"Symptom: {record.symptom}\n"
        f"Regex: {record.error_regex or ''}\n"
        f"Root cause: {record.root_cause}\n"
        f"Fix strategy: {record.fix_strategy}\n"
        f"Bad example: {record.bad_example or ''}\n"
        f"Good example: {record.good_example or ''}"
    )
    return ChunkRecord(
        chunk_id=stable_id("chunk", doc_id, record.error_id),
        doc_id=doc_id,
        doc_type="error_pattern",
        text=text,
        heading_path=[record.symptom],
        section_id=record.error_id,
        token_count=estimate_tokens(text),
        evidence_level="error_pattern",
        entities=record.tags,
        tags=record.tags,
        source_locator={"error_id": record.error_id, "symptom": record.symptom},
    )

