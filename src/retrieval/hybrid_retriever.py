"""Evidence retrievers for mock/local and existing RAG backends."""

from __future__ import annotations

from typing import Protocol

from src.retrieval.evidence_pack import EvidenceItem, EvidencePack
from src.retrieval.router import route_task


class EvidenceRetriever(Protocol):
    def retrieve(self, query: str, task_type: str | None = None) -> EvidencePack:
        ...


class MockEvidenceRetriever:
    """Static evidence for local development without a built index."""

    def retrieve(self, query: str, task_type: str | None = None) -> EvidencePack:
        routed = task_type or route_task(query).value
        pack = EvidencePack(query=query, task_type=routed)
        pack.official_rules.extend([
            EvidenceItem(
                content="Vitis HLS top functions should expose stable C/C++ arguments and use INTERFACE pragmas to define memory/control protocols.",
                source="AMD Vitis HLS UG1399",
                evidence_type="official_rule",
                chunk_id="mock_ug1399_interface",
                evidence_level="official",
            ),
            EvidenceItem(
                content="PIPELINE can improve loop initiation interval; use it near the loop or function region being optimized.",
                source="AMD Vitis HLS UG1399",
                evidence_type="official_rule",
                chunk_id="mock_ug1399_pipeline",
                evidence_level="official",
            ),
        ])
        pack.code_examples.append(EvidenceItem(
            content="Vector add kernels commonly use m_axi for input/output arrays and s_axilite for scalar control arguments.",
            source="Xilinx/Vitis-HLS-Introductory-Examples",
            evidence_type="code_example",
            chunk_id="mock_vadd_example",
            evidence_level="example",
        ))
        pack.error_patterns.append(EvidenceItem(
            content="If hls::stream is unknown, include <hls_stream.h>; if ap_uint is unknown, include <ap_int.h>.",
            source="local_error_patterns",
            evidence_type="error_pattern",
            chunk_id="mock_headers_error",
            evidence_level="derived",
        ))
        pack.rocm_notes.append(EvidenceItem(
            content="On ROCm, serve Qwen2.5-14B-Instruct through vLLM OpenAI-compatible API and record latency, VRAM, and GPU utilization.",
            source="ROCm runbook",
            evidence_type="rocm_note",
            chunk_id="mock_rocm_vllm",
            evidence_level="engineering",
        ))
        return pack


class ExistingRAGEvidenceRetriever:
    """Adapter around the current src.rag.Retriever without changing old code."""

    def __init__(self, config: dict) -> None:
        retrieval = config.get("retrieval", {})
        from src.rag.retriever import Retriever

        self.retriever = Retriever(
            chroma_path=retrieval.get("chroma_path", "data/chroma"),
            collection_name=retrieval.get("collection_name", "fpga_papers"),
            top_k=int(retrieval.get("evidence_top_k", 6)),
        )
        self.top_k = int(retrieval.get("evidence_top_k", 6))

    def retrieve(self, query: str, task_type: str | None = None) -> EvidencePack:
        routed = task_type or route_task(query).value
        pack = EvidencePack(query=query, task_type=routed)
        hits = self.retriever.search_all(query, top_k=self.top_k)
        for hit in hits:
            item = EvidenceItem(
                content=hit.text[:1200],
                source=str(hit.metadata.get("source") or hit.metadata.get("source_file") or hit.doc_id),
                evidence_type=str(hit.metadata.get("doc_type") or "official_rule"),
                title=str(hit.metadata.get("title") or ""),
                page=hit.metadata.get("page"),
                file_path=hit.metadata.get("file_path"),
                chunk_id=hit.doc_id,
                score=hit.score,
                metadata=hit.metadata,
            )
            self._add_item(pack, item)
        return pack

    @staticmethod
    def _add_item(pack: EvidencePack, item: EvidenceItem) -> None:
        evidence_type = item.evidence_type.lower()
        if "code" in evidence_type or "example" in evidence_type:
            pack.code_examples.append(item)
        elif "paper" in evidence_type:
            pack.paper_methods.append(item)
        elif "error" in evidence_type:
            pack.error_patterns.append(item)
        elif "rocm" in evidence_type:
            pack.rocm_notes.append(item)
        else:
            pack.official_rules.append(item)


def build_evidence_retriever(config: dict) -> EvidenceRetriever:
    backend = config.get("retrieval", {}).get("backend", "mock")
    if backend == "mock":
        return MockEvidenceRetriever()
    if backend == "processed":
        from src.kb_ingest.retrieval.hybrid_retriever import ProcessedHybridRetriever

        processed_dir = config.get("paths", {}).get("processed_data", "data/processed")
        return ProcessedHybridRetriever(processed_dir)
    if backend == "existing_rag":
        return ExistingRAGEvidenceRetriever(config)
    raise ValueError(f"Unsupported retrieval backend: {backend}")
