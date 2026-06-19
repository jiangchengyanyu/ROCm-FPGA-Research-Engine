"""Code chunker using symbol-level extraction."""

from __future__ import annotations

from src.kb_ingest.enrichers.code_symbol_extractor import extract_code_units
from src.kb_ingest.enrichers.metadata_enricher import estimate_tokens, extract_entities
from src.kb_ingest.loaders.pdf_loader import LoadedDocument
from src.kb_ingest.schemas import ChunkRecord, CodeUnitRecord, stable_id


def chunk_code(doc: LoadedDocument, doc_id: str) -> tuple[list[ChunkRecord], list[CodeUnitRecord]]:
    code = doc.text
    units = extract_code_units(code, doc.path, doc_id)
    chunks: list[ChunkRecord] = []
    for unit in units:
        description = (
            f"Code unit {unit.symbol_name or 'file'} in {unit.file_path}. "
            f"Pragmas: {', '.join(unit.pragmas) or 'none'}. "
            f"Interfaces: {', '.join(unit.hls_interfaces) or 'none'}.\n\n"
            f"```{unit.language}\n{unit.code}\n```"
        )
        chunks.append(ChunkRecord(
            chunk_id=stable_id("chunk", unit.code_unit_id),
            doc_id=doc_id,
            doc_type="code",
            text=description,
            heading_path=[unit.file_path, unit.symbol_name or "file"],
            section_id=unit.symbol_name,
            token_count=estimate_tokens(description),
            evidence_level="code_example",
            entities=extract_entities(description),
            tags=unit.tags,
            source_locator={"source_path": doc.path, "symbol_name": unit.symbol_name, "code_unit_id": unit.code_unit_id},
        ))
    return chunks, units

