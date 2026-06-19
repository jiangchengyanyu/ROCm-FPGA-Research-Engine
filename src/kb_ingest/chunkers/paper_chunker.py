"""Paper chunker and paper-card builder."""

from __future__ import annotations

import re

from src.kb_ingest.enrichers.metadata_enricher import estimate_tokens, extract_entities, extract_tags, title_from_text, year_from_text_or_name
from src.kb_ingest.loaders.pdf_loader import LoadedDocument
from src.kb_ingest.schemas import ChunkRecord, PaperCardRecord, stable_id


SECTION_RE = re.compile(r"^\s*(abstract|introduction|related work|method|approach|architecture|evaluation|experiment|results?|discussion|conclusion)\b.*$", re.IGNORECASE | re.MULTILINE)


def _paper_sections(text: str) -> list[tuple[str, str]]:
    matches = list(SECTION_RE.finditer(text))
    if not matches:
        return [("body", text)]
    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        title = match.group(0).strip()[:120]
        sections.append((title, text[start:end].strip()))
    return sections


def chunk_paper(doc: LoadedDocument, doc_id: str, max_chars: int = 3600) -> tuple[list[ChunkRecord], PaperCardRecord]:
    text = doc.text
    chunks: list[ChunkRecord] = []
    for section_idx, (heading, body) in enumerate(_paper_sections(text)):
        for part_idx, start in enumerate(range(0, len(body), max_chars)):
            part = body[start:start + max_chars].strip()
            if not part:
                continue
            chunk_id = stable_id("chunk", doc_id, section_idx, part_idx, part[:120])
            chunks.append(ChunkRecord(
                chunk_id=chunk_id,
                doc_id=doc_id,
                doc_type="paper",
                text=part,
                heading_path=[heading],
                section_id=f"s{section_idx}",
                token_count=estimate_tokens(part),
                evidence_level="paper_claim",
                entities=extract_entities(part),
                tags=extract_tags(part),
                source_locator={"source_path": doc.path, "section": heading},
            ))

    title = title_from_text(text, doc.title)
    tags = extract_tags(text)
    card = PaperCardRecord(
        paper_id=doc_id,
        title=title,
        year=year_from_text_or_name(text, doc.path),
        authors=[],
        task=[t for t in tags if t in {"transformer", "cnn", "sparse"}],
        method_keywords=[t for t in tags if t in {"quantization", "systolic_array", "DATAFLOW", "PIPELINE"}],
        hardware_keywords=[t for t in tags if t in {"BRAM", "URAM", "m_axi"}] + ["FPGA"],
        model_keywords=[t for t in tags if t in {"transformer", "cnn"}],
        contribution_summary=text[:700].replace("\n", " "),
        limitation_summary="",
        relevant_chunks=[c.chunk_id for c in chunks[:5]],
    )
    return chunks, card

