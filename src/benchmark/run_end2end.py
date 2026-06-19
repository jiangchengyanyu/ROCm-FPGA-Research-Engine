"""End-to-end benchmark runner for the refactored agent pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.agent.orchestrator import AgentOrchestrator
from src.common.config import load_config
from src.common.io import read_jsonl, write_csv, write_json


CSV_FIELDS = [
    "task_id",
    "task_type",
    "passed",
    "latency_s",
    "generation_latency_s",
    "retrieval_latency_s",
    "verify_latency_s",
    "repair_rounds",
    "input_tokens",
    "output_tokens",
    "tokens_per_second",
    "num_official_rules",
    "num_code_examples",
    "num_paper_methods",
    "num_error_patterns",
    "error",
    "run_dir",
]


def run_benchmark(
    config: dict[str, Any],
    input_path: str | Path,
    output_path: str | Path,
    limit: int | None = None,
    continue_on_error: bool = False,
) -> list[dict[str, Any]]:
    tasks = read_jsonl(input_path)
    if limit is not None:
        tasks = tasks[:limit]
    agent = AgentOrchestrator(config)
    rows: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks, start=1):
        task_id = task.get("task_id") or task.get("id") or f"task_{idx:03d}"
        prompt = task.get("prompt") or task.get("input") or task.get("query") or ""
        if not prompt:
            raise ValueError(f"Task {task_id} has no prompt/input/query field")
        try:
            result = agent.run(prompt, task_id=task_id)
            report = result.verifier_report or {}
            metrics = result.metrics
            row = {
                "task_id": result.task_id,
                "task_type": result.task_type,
                "passed": bool(report.get("passed", False)),
                "latency_s": round(float(metrics.get("latency_s", 0.0)), 4),
                "generation_latency_s": round(float(metrics.get("generation_latency_s", 0.0)), 4),
                "retrieval_latency_s": round(float(metrics.get("retrieval_latency_s", 0.0)), 4),
                "verify_latency_s": "",
                "repair_rounds": metrics.get("repair_rounds", 0),
                "input_tokens": metrics.get("input_tokens"),
                "output_tokens": metrics.get("output_tokens"),
                "tokens_per_second": round(float(metrics.get("tokens_per_second") or 0.0), 2),
                "num_official_rules": metrics.get("num_official_rules", 0),
                "num_code_examples": metrics.get("num_code_examples", 0),
                "num_paper_methods": metrics.get("num_paper_methods", 0),
                "num_error_patterns": metrics.get("num_error_patterns", 0),
                "error": "",
                "run_dir": result.run_dir,
            }
        except Exception as exc:
            if not continue_on_error:
                raise
            row = {
                "task_id": task_id,
                "task_type": task.get("task_type", "unknown"),
                "passed": False,
                "latency_s": 0,
                "generation_latency_s": 0,
                "retrieval_latency_s": 0,
                "verify_latency_s": "",
                "repair_rounds": 0,
                "input_tokens": "",
                "output_tokens": "",
                "tokens_per_second": "",
                "num_official_rules": 0,
                "num_code_examples": 0,
                "num_paper_methods": 0,
                "num_error_patterns": 0,
                "error": str(exc)[:1000],
                "run_dir": "",
            }
        rows.append(row)
    write_csv(output_path, rows, CSV_FIELDS)
    summary_path = Path(output_path).with_suffix(".summary.json")
    passed = sum(1 for row in rows if row["passed"])
    write_json(summary_path, {
        "input": str(input_path),
        "output": str(output_path),
        "count": len(rows),
        "passed": passed,
        "pass_rate": passed / max(len(rows), 1),
    })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ROCm-FPGA agent benchmark.")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--input", default="data/benchmark/sample_tasks.jsonl")
    parser.add_argument("--output", default="benchmark/results/sample_results.csv")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    rows = run_benchmark(
        config,
        args.input,
        args.output,
        limit=args.limit,
        continue_on_error=args.continue_on_error,
    )
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
