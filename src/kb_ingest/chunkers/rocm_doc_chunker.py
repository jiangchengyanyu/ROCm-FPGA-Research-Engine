"""ROCm/vLLM/profiling document chunker."""

from __future__ import annotations

import re

from src.kb_ingest.enrichers.metadata_enricher import estimate_tokens, extract_entities
from src.kb_ingest.loaders.pdf_loader import LoadedDocument
from src.kb_ingest.schemas import ChunkRecord, stable_id


ROCM_TAGS = {
    "rocm_install": r"install|apt|amdgpu|rocm",
    "docker": r"docker|container",
    "vllm": r"vllm|openai-compatible",
    "profiling": r"profile|profiling|trace",
    "rocprof": r"rocprof|rocprofiler",
    "amd_smi": r"amd-smi",
    "hip": r"\bHIP\b|hipcc",
    "ck": r"Composable Kernel|\bCK\b",
}


def _rocm_tags(text: str) -> list[str]:
    return [tag for tag, pattern in ROCM_TAGS.items() if re.search(pattern, text, flags=re.IGNORECASE)]


def chunk_rocm_doc(doc: LoadedDocument, doc_id: str, max_chars: int = 2600) -> list[ChunkRecord]:
    text = doc.text
    parts = re.split(r"(```.*?```)", text, flags=re.DOTALL)
    chunks: list[ChunkRecord] = []
    idx = 0
    buffer = ""
    for part in parts:
        if part.startswith("```"):
            payload = part
            tags = _rocm_tags(payload)
            chunks.append(ChunkRecord(
                chunk_id=stable_id("chunk", doc_id, idx, payload[:100]),
                doc_id=doc_id,
                doc_type="rocm_doc",
                text=payload,
                heading_path=[doc.title],
                section_id=f"cmd_{idx}",
                token_count=estimate_tokens(payload),
                evidence_level="general",
                entities=extract_entities(payload),
                tags=tags,
                source_locator={"source_path": doc.path},
            ))
            idx += 1
            continue
        buffer += part
        while len(buffer) >= max_chars:
            payload = buffer[:max_chars]
            buffer = buffer[max_chars:]
            chunks.append(ChunkRecord(
                chunk_id=stable_id("chunk", doc_id, idx, payload[:100]),
                doc_id=doc_id,
                doc_type="rocm_doc",
                text=payload.strip(),
                heading_path=[doc.title],
                section_id=f"s{idx}",
                token_count=estimate_tokens(payload),
                evidence_level="general",
                entities=extract_entities(payload),
                tags=_rocm_tags(payload),
                source_locator={"source_path": doc.path},
            ))
            idx += 1
    if buffer.strip():
        chunks.append(ChunkRecord(
            chunk_id=stable_id("chunk", doc_id, idx, buffer[:100]),
            doc_id=doc_id,
            doc_type="rocm_doc",
            text=buffer.strip(),
            heading_path=[doc.title],
            section_id=f"s{idx}",
            token_count=estimate_tokens(buffer),
            evidence_level="general",
            entities=extract_entities(buffer),
            tags=_rocm_tags(buffer),
            source_locator={"source_path": doc.path},
        ))
    return chunks
