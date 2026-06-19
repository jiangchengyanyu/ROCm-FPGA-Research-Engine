"""Summarize benchmark JSONL output into a small markdown report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/benchmark_results.jsonl")
    parser.add_argument("--output", default="outputs/benchmark_summary.md")
    args = parser.parse_args()

    path = Path(args.input)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    total = len(rows)
    verified = sum(1 for r in rows if r.get("verification_passed") is True)
    errors = sum(1 for r in rows if r.get("llm_error"))
    avg_ms = sum(float(r.get("total_ms", 0)) for r in rows) / max(total, 1)
    avg_tps = sum(float(r.get("approx_tokens_per_s", 0)) for r in rows) / max(total, 1)

    task_counts = {}
    for r in rows:
        task_counts[r.get("task_type", "unknown")] = task_counts.get(r.get("task_type", "unknown"), 0) + 1

    lines = [
        "# Benchmark Summary",
        "",
        f"- cases: {total}",
        f"- verification_pass_count: {verified}",
        f"- verification_pass_rate: {verified / max(total, 1):.2%}",
        f"- llm_error_count: {errors}",
        f"- avg_total_ms: {avg_ms:.2f}",
        f"- avg_approx_tokens_per_s: {avg_tps:.2f}",
        "",
        "## Task counts",
        "",
    ]
    for task, count in sorted(task_counts.items()):
        lines.append(f"- {task}: {count}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(out))


if __name__ == "__main__":
    main()
