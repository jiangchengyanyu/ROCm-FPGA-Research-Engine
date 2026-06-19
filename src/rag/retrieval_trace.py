"""Structured retrieval trace for RAG explainability."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TraceResult:
    doc_id: str
    source_file: str
    title: str
    score: float
    excerpt: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalTrace:
    query: str
    rewritten_queries: list[str] = field(default_factory=list)
    dense_results: list[TraceResult] = field(default_factory=list)
    bm25_results: list[TraceResult] = field(default_factory=list)
    rrf_results: list[TraceResult] = field(default_factory=list)
    rerank_results: list[TraceResult] = field(default_factory=list)
    final_context: list[TraceResult] = field(default_factory=list)
    timing_ms: dict[str, float] = field(default_factory=lambda: {
        "embedding": 0.0,
        "dense": 0.0,
        "bm25": 0.0,
        "rrf": 0.0,
        "rerank": 0.0,
        "total": 0.0,
    })

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def result_to_trace(result: Any, fallback_text: str = "") -> TraceResult:
    metadata = getattr(result, "metadata", {}) or {}
    text = getattr(result, "text", fallback_text) or fallback_text
    return TraceResult(
        doc_id=str(getattr(result, "doc_id", "")),
        source_file=str(metadata.get("source_file", metadata.get("source", "unknown"))),
        title=str(metadata.get("title", "")),
        score=float(getattr(result, "score", 0.0) or 0.0),
        excerpt=text.replace("\n", " ")[:280],
        metadata=dict(metadata),
    )


def trace_to_markdown(trace: RetrievalTrace, limit: int = 5) -> str:
    lines = [
        "## Retrieval Trace",
        f"- Query: {trace.query}",
        f"- Timing: {trace.timing_ms}",
        "",
    ]
    sections = [
        ("Dense Top-k", trace.dense_results),
        ("BM25 Top-k", trace.bm25_results),
        ("RRF Fusion", trace.rrf_results),
        ("Rerank", trace.rerank_results),
        ("Final Context", trace.final_context),
    ]
    for title, results in sections:
        lines.append(f"### {title}")
        if not results:
            lines.append("- No results")
            continue
        for idx, item in enumerate(results[:limit], 1):
            label = item.title or item.source_file or item.doc_id
            lines.append(f"{idx}. **{label}** score={item.score:.4f} source=`{item.source_file}`")
            if item.excerpt:
                lines.append(f"   - {item.excerpt}")
    return "\n".join(lines)
