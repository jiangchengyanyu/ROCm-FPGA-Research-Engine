"""Adapter exposing processed knowledge as an EvidenceRetriever."""

from __future__ import annotations

from src.kb_ingest.retrieval.evidence_pack_builder import ProcessedEvidencePackBuilder


class ProcessedHybridRetriever:
    def __init__(self, processed_dir: str = "data/processed") -> None:
        self.builder = ProcessedEvidencePackBuilder(processed_dir)

    def retrieve(self, query: str, task_type: str | None = None):
        pack = self.builder.build(query)
        if task_type:
            pack.task_type = task_type
        return pack
