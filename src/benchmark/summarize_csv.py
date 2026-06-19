"""Summarize end-to-end benchmark CSV into JSON and Markdown."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


NUMERIC_FIELDS = [
    "latency_s",
    "generation_latency_s",
    "retrieval_latency_s",
    "repair_rounds",
    "input_tokens",
    "output_tokens",
    "tokens_per_second",
    "num_official_rules",
    "num_code_examples",
    "num_paper_methods",
    "num_error_patterns",
]


def _float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key) or 0)
    except ValueError:
        return 0.0


def summarize_csv(input_csv: str | Path) -> dict[str, Any]:
    with Path(input_csv).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    count = len(rows)
    passed = sum(1 for r in rows if str(r.get("passed", "")).lower() == "true")
    task_types: dict[str, int] = {}
    for row in rows:
        task_types[row.get("task_type", "unknown")] = task_types.get(row.get("task_type", "unknown"), 0) + 1

    averages = {}
    for field in NUMERIC_FIELDS:
        vals = [_float(row, field) for row in rows]
        averages[field] = statistics.mean(vals) if vals else 0.0

    return {
        "input": str(input_csv),
        "count": count,
        "passed": passed,
        "pass_rate": passed / max(count, 1),
        "task_types": task_types,
        "averages": averages,
        "note": "Mock/local results validate pipeline structure only. Real quality/performance must be measured on the remote ROCm 14B deployment.",
    }


def to_markdown(summary: dict[str, Any]) -> str:
    avg = summary["averages"]
    lines = [
        "# Benchmark Summary",
        "",
        f"- Input: `{summary['input']}`",
        f"- Tasks: {summary['count']}",
        f"- Passed: {summary['passed']}",
        f"- Pass rate: {summary['pass_rate']:.1%}",
        f"- Avg latency: {avg['latency_s']:.4f} s",
        f"- Avg retrieval latency: {avg['retrieval_latency_s']:.4f} s",
        f"- Avg generation latency: {avg['generation_latency_s']:.4f} s",
        f"- Avg repair rounds: {avg['repair_rounds']:.2f}",
        "",
        "## Evidence Pack Averages",
        "",
        f"- Official rules: {avg['num_official_rules']:.2f}",
        f"- Code examples: {avg['num_code_examples']:.2f}",
        f"- Paper methods: {avg['num_paper_methods']:.2f}",
        f"- Error patterns: {avg['num_error_patterns']:.2f}",
        "",
        "## Task Types",
        "",
    ]
    for task_type, n in sorted(summary["task_types"].items()):
        lines.append(f"- {task_type}: {n}")
    lines.extend(["", f"> {summary['note']}"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    args = parser.parse_args()

    summary = summarize_csv(args.input)
    input_path = Path(args.input)
    json_path = Path(args.output_json) if args.output_json else input_path.with_suffix(".summary.json")
    md_path = Path(args.output_md) if args.output_md else input_path.with_suffix(".summary.md")
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(summary), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
