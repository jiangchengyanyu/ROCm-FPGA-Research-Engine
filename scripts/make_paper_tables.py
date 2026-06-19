"""Generate paper/PPT-ready Markdown tables from collected ROCm evidence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def pct(value: Any) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except Exception:
        return "missing"


def mean(rows: list[dict[str, str]], key: str) -> str:
    vals = []
    for row in rows:
        try:
            vals.append(float(row.get(key) or 0))
        except ValueError:
            pass
    return f"{sum(vals) / max(len(vals), 1):.4f}" if vals else "missing"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def table_model_serving(inventory: dict[str, Any]) -> str:
    rocm_env = inventory.get("evidence_files", {}).get("rocm_env_json", {})
    startup = inventory.get("evidence_files", {}).get("vllm_startup_log", {})
    observed = inventory.get("previous_observed_results", {})
    return "\n".join([
        "# Table: ROCm Model Serving Evidence",
        "",
        "| Item | Reproduced evidence | Previous observed reference |",
        "|---|---|---|",
        f"| ROCm environment | {rocm_env.get('status', 'missing, need rerun')} | torch={observed.get('environment', {}).get('torch', 'unknown')} |",
        f"| vLLM startup log | {startup.get('status', 'missing, need rerun')} | vLLM={observed.get('environment', {}).get('vllm', 'unknown')} |",
        "| Model | need remote log | Qwen2.5-14B-Instruct, 28G, 8 safetensor shards |",
        "| Endpoint | need remote `/v1/models` evidence | http://127.0.0.1:8000/v1 |",
    ])


def table_agent_benchmark(root: Path, inventory: dict[str, Any]) -> str:
    rows = read_csv_rows(root / "benchmark/results/e2e_results.csv")
    local_rows = read_csv_rows(root / "benchmark/results/full_results_processed.csv")
    source = "reproduced ROCm" if rows else "local mock validation"
    data = rows or local_rows
    passed = sum(1 for row in data if str(row.get("passed", "")).lower() == "true")
    pass_rate = passed / max(len(data), 1) if data else None
    return "\n".join([
        "# Table: Agent Benchmark",
        "",
        "| Metric | Value | Source |",
        "|---|---:|---|",
        f"| Tasks | {len(data) if data else 'missing'} | {source if data else 'missing, need rerun'} |",
        f"| Passed | {passed if data else 'missing'} | {source if data else 'missing, need rerun'} |",
        f"| Pass rate | {pct(pass_rate) if pass_rate is not None else 'missing'} | {source if data else 'missing, need rerun'} |",
        f"| Mean latency s | {mean(data, 'latency_s')} | {source if data else 'missing, need rerun'} |",
        f"| Mean tokens/s | {mean(data, 'tokens_per_second')} | {source if data else 'missing, need rerun'} |",
        f"| Mean repair rounds | {mean(data, 'repair_rounds')} | {source if data else 'missing, need rerun'} |",
    ])


def table_single_card_concurrency(inventory: dict[str, Any]) -> str:
    item = inventory.get("evidence_files", {}).get("single_card_concurrency_csv", {})
    observed = inventory.get("previous_observed_results", {}).get("single_card_concurrency", {})
    return "\n".join([
        "# Table: Single-Card Serving Concurrency",
        "",
        "| Metric | Reproduced evidence | Previous observed reference |",
        "|---|---|---:|",
        f"| Concurrency CSV | {item.get('status', 'missing, need rerun')} | - |",
        f"| 2 requests speedup | missing, need rerun | {observed.get('2_requests_speedup', 'unknown')} |",
        f"| 4 requests speedup | missing, need rerun | {observed.get('4_requests_speedup', 'unknown')} |",
        f"| 8 requests speedup | missing, need rerun | {observed.get('8_requests_speedup', 'unknown')} |",
        f"| Aggregate tokens/s sequential -> concurrent | missing, need rerun | {observed.get('sequential_tokens_per_second', 'unknown')} -> {observed.get('concurrent_tokens_per_second', 'unknown')} |",
    ])


def table_8gpu_scaling(inventory: dict[str, Any]) -> str:
    item = inventory.get("evidence_files", {}).get("eight_gpu_csv", {})
    observed = inventory.get("previous_observed_results", {}).get("eight_gpu_parallel", {})
    return "\n".join([
        "# Table: 8-GPU Task-Level Scaling",
        "",
        "| Metric | Reproduced evidence | Previous observed reference |",
        "|---|---|---:|",
        f"| Merged CSV | {item.get('status', 'missing, need rerun')} | - |",
        f"| Tasks | missing, need rerun | {observed.get('tasks', 'unknown')} |",
        f"| Pass rate | missing, need rerun | {pct(observed.get('pass_rate'))} |",
        f"| 8-GPU wall time s | missing, need rerun | {observed.get('wall_time_s', 'unknown')} |",
        f"| Estimated speedup | missing, need rerun | {observed.get('estimated_speedup', 'unknown')} |",
        f"| Aggregate output tokens/s | missing, need rerun | {observed.get('aggregate_output_tokens_per_second', 'unknown')} |",
    ])


def table_rocm_evidence(inventory: dict[str, Any]) -> str:
    lines = [
        "# Table: ROCm Evidence Checklist",
        "",
        "| Evidence | Status | Path |",
        "|---|---|---|",
    ]
    for key in ["rocm_env_json", "vllm_startup_log", "profile_bottleneck_md", "agent_stage_breakdown_csv", "maxsim_summary_md", "lora_smoke_summary_md"]:
        item = inventory.get("evidence_files", {}).get(key, {})
        lines.append(f"| {key} | {item.get('status', 'missing, need rerun')} | `{item.get('path', '')}` |")
    return "\n".join(lines)


def table_failure_analysis(root: Path) -> str:
    rows = read_csv_rows(root / "benchmark/results/e2e_results.csv") or read_csv_rows(root / "benchmark/results/full_results_processed.csv")
    failed = [row for row in rows if str(row.get("passed", "")).lower() != "true"]
    by_type: dict[str, int] = {}
    for row in failed:
        task_type = row.get("task_type", "unknown")
        by_type[task_type] = by_type.get(task_type, 0) + 1
    lines = [
        "# Table: Failure Analysis",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Failed tasks | {len(failed)} |",
        "",
        "## Failure By Task Type",
        "",
        "| Task type | Failures |",
        "|---|---:|",
    ]
    if by_type:
        for task_type, count in sorted(by_type.items()):
            lines.append(f"| {task_type} | {count} |")
    else:
        lines.append("| none | 0 |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--inventory", default="benchmark/results/rocm_result_inventory.json")
    parser.add_argument("--output-dir", default="docs/tables")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    inventory = load_json(root / args.inventory)
    if not inventory:
        raise SystemExit("Inventory not found. Run scripts/collect_rocm_results.py first.")

    out = root / args.output_dir
    write(out / "table_model_serving.md", table_model_serving(inventory))
    write(out / "table_agent_benchmark.md", table_agent_benchmark(root, inventory))
    write(out / "table_single_card_concurrency.md", table_single_card_concurrency(inventory))
    write(out / "table_8gpu_scaling.md", table_8gpu_scaling(inventory))
    write(out / "table_rocm_evidence.md", table_rocm_evidence(inventory))
    write(out / "table_failure_analysis.md", table_failure_analysis(root))
    print(f"Wrote tables to {out}")


if __name__ == "__main__":
    main()
