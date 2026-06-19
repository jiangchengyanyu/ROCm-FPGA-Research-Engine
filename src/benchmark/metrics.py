"""Benchmark metrics persistence for FPGA Knowledge Agent."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmark"


@dataclass
class QueryMetrics:
    query_id: str
    query: str
    intent_routing_ms: float = 0.0
    embedding_ms: float = 0.0
    dense_ms: float = 0.0
    bm25_ms: float = 0.0
    rrf_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_first_token_ms: float = 0.0
    total_latency_ms: float = 0.0
    answer_length: int = 0
    citation_count: int = 0
    tool_count: int = 0
    success: bool = True
    error: str = ""
    mode: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkSummary:
    generated_at: str
    count: int
    success_rate: float
    avg_latency_ms: float
    p50_latency_ms: float
    p90_latency_ms: float
    p95_latency_ms: float
    avg_citation_count: float
    avg_tool_count: float
    retrieval_breakdown_ms: dict[str, float] = field(default_factory=dict)

    def to_markdown(self) -> str:
        return (
            "# Benchmark Summary\n\n"
            f"- Generated: {self.generated_at}\n"
            f"- Queries: {self.count}\n"
            f"- Success rate: {self.success_rate:.1%}\n"
            f"- Average latency: {self.avg_latency_ms:.1f} ms\n"
            f"- P50/P90/P95: {self.p50_latency_ms:.1f} / {self.p90_latency_ms:.1f} / {self.p95_latency_ms:.1f} ms\n"
            f"- Average citations: {self.avg_citation_count:.2f}\n"
            f"- Average tools: {self.avg_tool_count:.2f}\n\n"
            "## Retrieval Breakdown\n\n"
            + "\n".join(f"- {k}: {v:.1f} ms" for k, v in self.retrieval_breakdown_ms.items())
        )


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(int(round((len(values) - 1) * percentile)), len(values) - 1)
    return values[idx]


def summarize(metrics: list[QueryMetrics]) -> BenchmarkSummary:
    latencies = [m.total_latency_ms for m in metrics]
    successes = [m for m in metrics if m.success]
    def avg(field: str) -> float:
        vals = [float(getattr(m, field)) for m in metrics]
        return statistics.mean(vals) if vals else 0.0
    return BenchmarkSummary(
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        count=len(metrics),
        success_rate=len(successes) / max(len(metrics), 1),
        avg_latency_ms=statistics.mean(latencies) if latencies else 0.0,
        p50_latency_ms=_percentile(latencies, 0.50),
        p90_latency_ms=_percentile(latencies, 0.90),
        p95_latency_ms=_percentile(latencies, 0.95),
        avg_citation_count=avg("citation_count"),
        avg_tool_count=avg("tool_count"),
        retrieval_breakdown_ms={
            "intent_routing": avg("intent_routing_ms"),
            "embedding": avg("embedding_ms"),
            "dense": avg("dense_ms"),
            "bm25": avg("bm25_ms"),
            "rrf": avg("rrf_ms"),
            "rerank": avg("rerank_ms"),
            "llm_first_token": avg("llm_first_token_ms"),
        },
    )


def save_benchmark(metrics: list[QueryMetrics]) -> BenchmarkSummary:
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    summary = summarize(metrics)
    latest = {
        "summary": asdict(summary),
        "queries": [m.to_dict() for m in metrics],
    }
    (BENCHMARK_DIR / "latest_metrics.json").write_text(
        json.dumps(latest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with open(BENCHMARK_DIR / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(latest, ensure_ascii=False) + "\n")
    (BENCHMARK_DIR / "summary.md").write_text(summary.to_markdown(), encoding="utf-8")
    return summary


def load_latest() -> dict[str, Any]:
    path = BENCHMARK_DIR / "latest_metrics.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
