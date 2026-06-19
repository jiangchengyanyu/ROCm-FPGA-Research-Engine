"""Build structured Evidence Pack from processed JSONL files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.kb_ingest.indexes.bm25_index import build_bm25_index, search_bm25
from src.kb_ingest.manifest import read_jsonl
from src.retrieval.evidence_pack import EvidenceItem, EvidencePack
from src.retrieval.router import TaskType, route_task


TASK_DOC_TYPES = {
    TaskType.MANUAL_RULE.value: {"manual", "rocm_doc"},
    TaskType.PAPER_METHOD.value: {"paper"},
    TaskType.CODE_EXAMPLE.value: {"code", "manual"},
    TaskType.ERROR_DIAGNOSIS.value: {"error_pattern", "manual", "code"},
    TaskType.ROCM_PLATFORM.value: {"rocm_doc", "manual"},
    TaskType.MIXED_DESIGN.value: {"manual", "code", "paper", "error_pattern"},
}

TASK_GROUPS = {
    TaskType.MANUAL_RULE.value: [({"manual"}, 8)],
    TaskType.PAPER_METHOD.value: [({"paper"}, 8), ({"manual"}, 2)],
    TaskType.CODE_EXAMPLE.value: [({"code"}, 4), ({"manual"}, 4), ({"error_pattern"}, 1)],
    TaskType.ERROR_DIAGNOSIS.value: [({"error_pattern"}, 4), ({"manual"}, 3), ({"code"}, 2)],
    TaskType.ROCM_PLATFORM.value: [({"rocm_doc"}, 4), ({"manual"}, 3)],
    TaskType.MIXED_DESIGN.value: [({"manual"}, 3), ({"code"}, 3), ({"paper"}, 2), ({"error_pattern"}, 1)],
}


class ProcessedEvidencePackBuilder:
    def __init__(self, processed_dir: str | Path = "data/processed") -> None:
        self.processed_dir = Path(processed_dir)
        self.chunks = read_jsonl(self.processed_dir / "chunks.jsonl")
        self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.index = build_bm25_index(self.chunks, self.processed_dir / "indexes" / "bm25_cache")

    def build(self, query: str, top_k: int = 8) -> EvidencePack:
        task_type = route_task(query).value
        pack = EvidencePack(query=query, task_type=task_type)
        selected: list[tuple[str, float]] = []
        seen: set[str] = set()
        for doc_types, quota in TASK_GROUPS.get(task_type, [(TASK_DOC_TYPES.get(task_type, set()), top_k)]):
            for chunk_id, score in search_bm25(self.index, query, top_k=max(quota * 4, quota), doc_types=doc_types):
                if chunk_id in seen:
                    continue
                selected.append((chunk_id, score))
                seen.add(chunk_id)
                if sum(1 for cid, _ in selected if self.chunk_by_id[cid].get("doc_type") in doc_types) >= quota:
                    break
        if len(selected) < top_k:
            doc_types = TASK_DOC_TYPES.get(task_type, None)
            for chunk_id, score in search_bm25(self.index, query, top_k=top_k * 4, doc_types=doc_types):
                if chunk_id not in seen:
                    selected.append((chunk_id, score))
                    seen.add(chunk_id)
                if len(selected) >= top_k:
                    break
        for chunk_id, score in selected:
            chunk = self.chunk_by_id[chunk_id]
            item = self._to_item(chunk, score)
            self._add(pack, item, chunk)
        return pack

    @staticmethod
    def _to_item(chunk: dict[str, Any], score: float) -> EvidenceItem:
        locator = chunk.get("source_locator", {})
        return EvidenceItem(
            content=chunk.get("text", "")[:1600],
            source=locator.get("source_path") or chunk.get("doc_id", ""),
            evidence_type=chunk.get("evidence_level", "general"),
            title=" / ".join(chunk.get("heading_path") or []),
            page=chunk.get("page_start"),
            file_path=locator.get("source_path"),
            chunk_id=chunk.get("chunk_id"),
            evidence_level=chunk.get("evidence_level", "general"),
            score=score,
            metadata=chunk,
        )

    @staticmethod
    def _add(pack: EvidencePack, item: EvidenceItem, chunk: dict[str, Any]) -> None:
        doc_type = chunk.get("doc_type")
        evidence = chunk.get("evidence_level")
        if doc_type == "code" or evidence == "code_example":
            pack.code_examples.append(item)
        elif doc_type == "paper":
            pack.paper_methods.append(item)
        elif doc_type == "error_pattern":
            pack.error_patterns.append(item)
        elif doc_type == "rocm_doc":
            pack.rocm_notes.append(item)
        else:
            pack.official_rules.append(item)
