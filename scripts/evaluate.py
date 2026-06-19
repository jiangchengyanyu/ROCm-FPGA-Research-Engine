"""Evaluation runner — measures Agent performance across retrieval configs.

Usage:
    python scripts/evaluate.py                      # run all 3 configs
    python scripts/evaluate.py --config dense       # dense only
    python scripts/evaluate.py --config rerank      # dense + reranker
    python scripts/evaluate.py --config hybrid      # dense + BM25 + RRF + reranker (full)
    python scripts/evaluate.py --limit 5            # only first 5 queries (quick test)
    python scripts/evaluate.py --verbose            # show tool calls

Compares:
  A) Dense-only: embedding → top_k (no reranker, no BM25)
  B) Dense+Rerank: embedding → top_k_initial → reranker → top_k
  C) Hybrid (full): dense + BM25 → RRF → reranker → top_k
"""

import asyncio
import json
import sys
import time
import re
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
from src.benchmark.metrics import QueryMetrics, save_benchmark


# ── Configs under test ──────────────────────────────────────────

CONFIGS = {
    "dense": {
        "label": "Dense-only",
        "use_rerank": False,
        "use_hybrid": False,
    },
    "rerank": {
        "label": "Dense + Reranker",
        "use_rerank": True,
        "use_hybrid": False,
    },
    "hybrid": {
        "label": "Dense + BM25 + RRF + Reranker",
        "use_rerank": True,
        "use_hybrid": True,
    },
}


# ── Data classes ────────────────────────────────────────────────

@dataclass
class QueryResult:
    query_id: str
    query: str
    expected_tool: str
    actual_tool: str
    answer: str
    latency_seconds: float
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "query_id": self.query_id,
            "query": self.query,
            "expected_tool": self.expected_tool,
            "actual_tool": self.actual_tool,
            "answer": self.answer[:500],
            "latency": round(self.latency_seconds, 3),
            "error": self.error,
        }


@dataclass
class JudgeScore:
    relevance: int   # 1-5
    accuracy: int    # 1-5
    completeness: int  # 1-5

    @property
    def total(self) -> float:
        return (self.relevance + self.accuracy + self.completeness) / 3.0


@dataclass
class EvalReport:
    config_name: str
    config_label: str
    results: list[QueryResult] = field(default_factory=list)
    scores: list[JudgeScore] = field(default_factory=list)
    tool_correct: int = 0
    total_latency: float = 0.0

    @property
    def tool_accuracy(self) -> float:
        return self.tool_correct / max(len(self.results), 1)

    @property
    def avg_latency(self) -> float:
        return self.total_latency / max(len(self.results), 1)

    @property
    def avg_score(self) -> float:
        return sum(s.total for s in self.scores) / max(len(self.scores), 1)

    def summary(self) -> dict:
        error_count = sum(1 for r in self.results if r.error)
        return {
            "config": self.config_label,
            "queries": len(self.results),
            "tool_accuracy": f"{self.tool_accuracy:.1%}",
            "avg_latency_s": f"{self.avg_latency:.2f}",
            "avg_quality_score": f"{self.avg_score:.2f}/5",
            "errors": error_count,
        }


# ── LLM Judge ───────────────────────────────────────────────────

JUDGE_PROMPT = """评估以下FPGA知识助手对用户问题的回答质量。

用户问题: {query}

助手回答: {answer}

请从以下三个维度评分（1-5分）：
- 相关性 (relevance): 回答是否与问题相关？是否回答了用户真正关心的内容？
- 准确性 (accuracy): 回答中的技术信息是否正确？（不考虑回答是否全面，只考虑是否有错误）
- 完整度 (completeness): 回答是否覆盖了问题的关键方面？

只输出JSON：
{{"relevance": <1-5>, "accuracy": <1-5>, "completeness": <1-5>}}"""


# ── Evaluation runner ───────────────────────────────────────────

def _extract_tool_from_response(response: str) -> str:
    import re
    matches = re.findall(r"Action:\s*(\w+)", response, re.IGNORECASE)
    return matches[-1] if matches else "none"


def _canonical_tool(tool: str) -> str:
    try:
        from src.agent.intent_router import canonical_tool
        return canonical_tool(tool)
    except Exception:
        return tool


def _llm_judge(llm, query: str, answer: str) -> JudgeScore:
    """Use LLM to score an answer."""
    prompt = JUDGE_PROMPT.format(query=query, answer=answer[:1000])
    try:
        response = llm.generate(prompt, max_tokens=128)
        # Extract JSON
        import re
        match = re.search(r"\{[^}]+\}", response)
        if match:
            data = json.loads(match.group())
            return JudgeScore(
                relevance=int(data.get("relevance", 3)),
                accuracy=int(data.get("accuracy", 3)),
                completeness=int(data.get("completeness", 3)),
            )
    except Exception:
        pass
    return JudgeScore(relevance=3, accuracy=3, completeness=3)


async def run_eval_config(
    config_name: str,
    config: dict,
    queries: list[dict],
    verbose: bool = False,
) -> EvalReport:
    """Run evaluation for a single retrieval config."""
    from src.agent.agent import Agent
    from src.rag.retriever import Retriever, BM25Manager
    from src.rag.reranker import Reranker
    from src.models.llm import LLM

    llm = LLM.from_yaml()

    # Build tools with correctly configured Retrievers for this config.
    # Tools pass use_rerank=True but it's harmless when reranker is None.
    # BM25 auto-disables when bm25_manager is None.
    try:
        reranker = Reranker.from_yaml() if config["use_rerank"] else None
    except Exception:
        reranker = None

    chroma_path = str(Path(__file__).resolve().parent.parent / "data" / "chroma")
    bm25_mgr = BM25Manager(chroma_path) if config["use_hybrid"] else None

    def _make_retriever(collection_name: str, top_k: int) -> Retriever:
        return Retriever(
            chroma_path=chroma_path,
            collection_name=collection_name,
            reranker=reranker,
            top_k=top_k,
            bm25_manager=bm25_mgr,
        )

    from src.agent.tools.paper_search import PaperSearchTool
    from src.agent.tools.code_analyzer import CodeAnalyzerTool
    from src.agent.tools.doc_qa import DocQATool
    from src.agent.tools.design_advisor import DesignAdvisorTool

    tools = [
        PaperSearchTool(_make_retriever("fpga_papers", 3)),
        CodeAnalyzerTool(_make_retriever("fpga_code", 3)),
        DocQATool(_make_retriever("fpga_docs", 3)),
        DesignAdvisorTool(_make_retriever("fpga_papers", 2)),
    ]

    agent = Agent(llm=llm, tools=tools)
    report = EvalReport(config_name=config_name, config_label=config["label"])
    metric_rows: list[QueryMetrics] = []

    for q in queries:
        qid = q["id"]
        query = q["query"]
        expected = q.get("expected_tool", "none")

        if verbose:
            print(f"\n  [{qid}] {query[:80]}...")

        agent.new_session()
        t_intent = time.perf_counter()
        try:
            from src.agent.intent_router import intent_candidates
            intent_candidates(query, top_n=3)
        except Exception:
            pass
        intent_ms = (time.perf_counter() - t_intent) * 1000
        start = time.perf_counter()
        actual_tool = "none"

        try:
            answer = await agent.run(query, verbose=verbose)
            latency = time.perf_counter() - start

            # Extract actual tool from agent memory (check all assistant messages)
            for msg in agent.memory.messages:
                if msg["role"] == "assistant":
                    tool = _extract_tool_from_response(msg["content"])
                    if tool:
                        actual_tool = tool

            result = QueryResult(
                query_id=qid,
                query=query,
                expected_tool=expected,
                actual_tool=actual_tool,
                answer=answer,
                latency_seconds=latency,
            )
            citation_count = len(set(re.findall(r"\[(\d+)\]", answer)))
            tool_count = len({
                _extract_tool_from_response(msg["content"])
                for msg in agent.memory.messages
                if msg["role"] == "assistant" and _extract_tool_from_response(msg["content"]) != "none"
            })
            metric_rows.append(QueryMetrics(
                query_id=qid,
                query=query,
                intent_routing_ms=round(intent_ms, 3),
                total_latency_ms=round(latency * 1000, 3),
                answer_length=len(answer),
                citation_count=citation_count,
                tool_count=tool_count,
                success=True,
                mode=config_name,
            ))

            # LLM judge
            score = _llm_judge(llm, query, answer)
            report.scores.append(score)

        except Exception as e:
            latency = time.perf_counter() - start
            result = QueryResult(
                query_id=qid,
                query=query,
                expected_tool=expected,
                actual_tool="error",
                answer="",
                latency_seconds=latency,
                error=str(e),
            )
            report.scores.append(JudgeScore(1, 1, 1))
            metric_rows.append(QueryMetrics(
                query_id=qid,
                query=query,
                intent_routing_ms=round(intent_ms, 3),
                total_latency_ms=round(latency * 1000, 3),
                success=False,
                error=str(e),
                mode=config_name,
            ))

        report.results.append(result)
        report.total_latency += result.latency_seconds
        if _canonical_tool(result.actual_tool) == expected:
            report.tool_correct += 1

        if not verbose:
            print(f"  [{qid}] tool={actual_tool} (expected {expected}) | "
                  f"latency={result.latency_seconds:.1f}s | "
                  f"score={report.scores[-1].total:.1f}")

    save_benchmark(metric_rows)
    return report


# ── Main ────────────────────────────────────────────────────────

async def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate FPGA Knowledge Agent")
    parser.add_argument("--config", choices=["dense", "rerank", "hybrid"], default=None,
                        help="Run a single config (default: all three)")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit to first N queries (0 = all)")
    parser.add_argument("--verbose", action="store_true",
                        help="Show tool execution details")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to JSON file")
    args = parser.parse_args()

    # Load test queries
    queries_path = Path(__file__).resolve().parent.parent / "tests" / "test_queries.yaml"
    with open(queries_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    all_queries = data["queries"]
    if args.limit and args.limit > 0:
        all_queries = all_queries[:args.limit]

    print(f"Loaded {len(all_queries)} queries from {queries_path}")
    print(f"Configs: {list(CONFIGS.keys()) if args.config is None else [args.config]}\n")

    configs_to_run = [args.config] if args.config else list(CONFIGS.keys())
    reports: list[EvalReport] = []

    for cfg_name in configs_to_run:
        cfg = CONFIGS[cfg_name]
        print(f"{'='*60}")
        print(f"Config: {cfg['label']}")
        print(f"{'='*60}")
        report = await run_eval_config(cfg_name, cfg, all_queries, verbose=args.verbose)
        reports.append(report)
        print(f"\n  {report.summary()}\n")

    # Summary table
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Config':<35} {'Tool Acc':<10} {'Latency':<10} {'Quality':<10}")
    print("-" * 65)
    for r in reports:
        s = r.summary()
        print(f"{s['config']:<35} {s['tool_accuracy']:<10} {s['avg_latency_s']+'s':<10} "
              f"{s['avg_quality_score']:<10}")

    # Save if requested
    if args.output:
        output = {
            "metadata": {
                "test_set": str(queries_path),
                "query_count": len(all_queries),
                "configs": [r.config_name for r in reports],
            },
            "reports": [
                {
                    "config": r.config_label,
                    "summary": r.summary(),
                    "results": [qr.to_dict() for qr in r.results],
                }
                for r in reports
            ],
        }
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = Path(__file__).resolve().parent.parent / output_path
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
