"""Collect model-parallel experiment artifacts without inventing results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


EXPECTED_FILES = {
    "tp_matrix_dir": "benchmark/results/model_parallel/tp_matrix",
    "tp_single_task_dir": "benchmark/results/model_parallel/tp_single_task",
    "hybrid_tp_dp_dir": "benchmark/results/model_parallel/hybrid_tp_dp",
    "gpu_samples_dir": "benchmark/results/model_parallel/gpu_samples",
    "tp_vs_dp_table": "docs/tables/table_tp_vs_dp.md",
    "feasibility_table": "docs/tables/table_model_parallel_feasibility.md",
    "hybrid_table": "docs/tables/table_hybrid_tp_dp.md",
    "model_parallel_report": "docs/paper_assets/model_parallel_report.md",
}


def load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception as exc:
        return {"parse_error": str(exc)}
    return {}


def collect(root: Path, result_root: Path) -> dict[str, Any]:
    result_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for path in sorted(result_root.rglob("*_summary.json")):
        if path.name in {"tp_dp_comparison_summary.json"}:
            continue
        data = load_json(path)
        summaries.append(
            {
                "path": str(path.relative_to(root)),
                "schema": data.get("schema", ""),
                "status": data.get("evidence_status", "available" if "parse_error" not in data else "parse_error"),
                "mode": data.get("mode", ""),
                "model_key": data.get("model_key", ""),
                "model_size_label": data.get("model_size_label", ""),
                "tp_size": data.get("tp_size", ""),
                "dp_groups": data.get("dp_groups", ""),
                "gpu_list": data.get("gpu_list", ""),
                "success_rate": data.get("success_rate", ""),
                "mean_latency_s": data.get("mean_latency_s", ""),
                "tokens_per_second": data.get("aggregate_output_tokens_per_second", ""),
                "error_sample": data.get("error_sample", ""),
            }
        )

    expected = {}
    for name, rel in EXPECTED_FILES.items():
        path = root / rel
        expected[name] = {
            "path": rel,
            "exists": path.exists(),
            "status": "available" if path.exists() else "missing, need rerun",
        }

    return {
        "schema": "model_parallel_result_index_v1",
        "result_root": str(result_root.relative_to(root)),
        "summary_count": len(summaries),
        "summaries": summaries,
        "expected_files": expected,
        "missing": [name for name, item in expected.items() if not item["exists"]],
    }


def to_markdown(index: dict[str, Any]) -> str:
    lines = [
        "# Model Parallel Result Index",
        "",
        "This index records produced TP/DP/Hybrid evidence. Missing items are marked explicitly as `missing, need rerun`.",
        "",
        "## Endpoint Summaries",
        "",
        "| Path | Status | Mode | Model | TP | DP | Success | Mean Latency | Tokens/s |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    if index["summaries"]:
        for item in index["summaries"]:
            success = item["success_rate"]
            if isinstance(success, (int, float)):
                success = f"{success:.2%}"
            lines.append(
                f"| `{item['path']}` | {item['status']} | {item['mode']} | {item['model_key']} | "
                f"{item['tp_size']} | {item['dp_groups']} | {success} | {item['mean_latency_s']} | {item['tokens_per_second']} |"
            )
    else:
        lines.append("| none | missing, need rerun |  |  |  |  |  |  |  |")

    lines.extend(["", "## Expected Files", "", "| Name | Status | Path |", "|---|---|---|"])
    for name, item in index["expected_files"].items():
        lines.append(f"| {name} | {item['status']} | `{item['path']}` |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--result-root", default="benchmark/results/model_parallel")
    parser.add_argument("--output-json", default="benchmark/results/model_parallel/model_parallel_result_index.json")
    parser.add_argument("--output-md", default="benchmark/results/model_parallel/model_parallel_result_index.md")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    result_root = (root / args.result_root).resolve()
    index = collect(root, result_root)
    out_json = root / args.output_json
    out_md = root / args.output_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(index), encoding="utf-8")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
