"""Generate TP/DP comparison tables from available evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def fmt(value: Any) -> str:
    if value in (None, ""):
        return "missing, need rerun"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def read_model_parallel_summaries(root: Path) -> list[dict[str, Any]]:
    result_root = root / "benchmark/results/model_parallel"
    rows = []
    for path in sorted(result_root.rglob("*_summary.json")):
        if path.name == "tp_dp_comparison_summary.json":
            continue
        data = load_json(path)
        if data:
            data["_path"] = str(path.relative_to(root))
            rows.append(data)
    return rows


def is_local_validation(item: dict[str, Any]) -> bool:
    return item.get("mode") == "local_smoke" or item.get("platform") == "local_validation"


def read_dp_summary(root: Path) -> dict[str, Any]:
    paths = [
        root / "benchmark/results/8gpu_parallel/e2e_8gpu_summary.json",
        root / "benchmark/results/platform_compare/rocm_8gpu_scaling/8gpu/e2e_8gpu_summary.json",
    ]
    for path in paths:
        data = load_json(path)
        if data:
            data["_path"] = str(path.relative_to(root))
            data["mode"] = "data_parallel_8gpu"
            data["tp_size"] = 1
            data["dp_groups"] = data.get("workers", 8)
            return data
    return {"status": "missing, need rerun", "mode": "data_parallel_8gpu"}


def build_summary(root: Path) -> dict[str, Any]:
    tp_rows = read_model_parallel_summaries(root)
    dp = read_dp_summary(root)
    return {
        "schema": "tp_dp_comparison_summary_v1",
        "tensor_parallel_summaries": tp_rows,
        "data_parallel_summary": dp,
        "notes": [
            "DP8 measures task-level throughput by sharding benchmark tasks across endpoints.",
            "TP measures single-request multi-GPU serving through vLLM tensor parallelism.",
            "Missing or OOM results must remain visible as feasibility evidence.",
        ],
    }


def make_tp_vs_dp_table(summary: dict[str, Any]) -> str:
    lines = [
        "# TP vs DP Evidence Table",
        "",
        "| Evidence | Mode | Model | GPUs per request | Parallel endpoints | Success | Latency / Wall Time | Tokens/s | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    dp = summary["data_parallel_summary"]
    if dp.get("status") == "missing, need rerun":
        lines.append("| DP8 benchmark | data_parallel | 14B | 1 | 8 | missing | missing | missing | missing, need rerun |")
    else:
        lines.append(
            f"| DP8 benchmark | data_parallel | 14B | 1 | {fmt(dp.get('workers'))} | "
            f"{fmt(dp.get('pass_rate'))} | {fmt(dp.get('wall_time_s'))} | "
            f"{fmt(dp.get('aggregate_output_tokens_per_second'))} | available |"
        )
    for item in summary["tensor_parallel_summaries"]:
        if is_local_validation(item):
            continue
        if item.get("mode") not in {"single_gpu", "tensor_parallel", "hybrid_tp_dp", "local_smoke"}:
            continue
        endpoints = item.get("dp_groups") if item.get("mode") == "hybrid_tp_dp" else 1
        lines.append(
            f"| `{item.get('_path', '')}` | {fmt(item.get('mode'))} | {fmt(item.get('model_key'))} | "
            f"{fmt(item.get('tp_size'))} | {fmt(endpoints)} | {fmt(item.get('success_rate'))} | "
            f"{fmt(item.get('mean_latency_s'))} | {fmt(item.get('aggregate_output_tokens_per_second'))} | "
            f"{fmt(item.get('evidence_status'))} |"
        )
    return "\n".join(lines) + "\n"


def make_feasibility_table(summary: dict[str, Any]) -> str:
    lines = [
        "# Model Parallel Feasibility Table",
        "",
        "| Model | Mode | TP | GPU List | Status | Error Sample |",
        "|---|---|---:|---|---|---|",
    ]
    rows = [item for item in summary["tensor_parallel_summaries"] if not is_local_validation(item)]
    if not rows:
        lines.append("| missing | missing |  |  | missing, need rerun |  |")
    for item in rows:
        error = str(item.get("error_sample", "")).replace("\n", " ")[:160]
        lines.append(
            f"| {fmt(item.get('model_key'))} | {fmt(item.get('mode'))} | {fmt(item.get('tp_size'))} | "
            f"{fmt(item.get('gpu_list'))} | {fmt(item.get('evidence_status'))} | {error} |"
        )
    return "\n".join(lines) + "\n"


def make_hybrid_table(summary: dict[str, Any]) -> str:
    lines = [
        "# Hybrid TPxDP Evidence Table",
        "",
        "| Model | Mode | TP | DP Groups | GPU List | Success | Tokens/s | Status |",
        "|---|---|---:|---:|---|---:|---:|---|",
    ]
    rows = [
        item
        for item in summary["tensor_parallel_summaries"]
        if item.get("mode") == "hybrid_tp_dp" and not is_local_validation(item)
    ]
    if not rows:
        lines.append("| missing | hybrid_tp_dp |  |  |  |  |  | missing, need rerun |")
    for item in rows:
        lines.append(
            f"| {fmt(item.get('model_key'))} | {fmt(item.get('mode'))} | {fmt(item.get('tp_size'))} | "
            f"{fmt(item.get('dp_groups'))} | {fmt(item.get('gpu_list'))} | {fmt(item.get('success_rate'))} | "
            f"{fmt(item.get('aggregate_output_tokens_per_second'))} | {fmt(item.get('evidence_status'))} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-json", default="benchmark/results/model_parallel/tp_dp_comparison_summary.json")
    parser.add_argument("--output-md", default="benchmark/results/model_parallel/tp_dp_comparison_summary.md")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    summary = build_summary(root)
    out_json = root / args.output_json
    out_md = root / args.output_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(make_tp_vs_dp_table(summary), encoding="utf-8")

    table_dir = root / "docs/tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    (table_dir / "table_tp_vs_dp.md").write_text(make_tp_vs_dp_table(summary), encoding="utf-8")
    (table_dir / "table_model_parallel_feasibility.md").write_text(make_feasibility_table(summary), encoding="utf-8")
    (table_dir / "table_hybrid_tp_dp.md").write_text(make_hybrid_table(summary), encoding="utf-8")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    print(f"Wrote {table_dir / 'table_tp_vs_dp.md'}")


if __name__ == "__main__":
    main()
