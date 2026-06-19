"""Collect ROCm run evidence into a machine-readable inventory.

This script does not invent missing results. It records what files exist,
summarizes available CSV/JSON/Markdown artifacts, and marks missing evidence
as "missing, need rerun" so final reports stay honest.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


EVIDENCE_FILES = {
    "single_card_agent_csv": "benchmark/results/e2e_results.csv",
    "single_card_agent_summary_md": "benchmark/results/e2e_results.summary.md",
    "demo_csv": "benchmark/results/demo_results.csv",
    "demo_summary_md": "benchmark/results/demo_results.summary.md",
    "local_full_csv": "benchmark/results/full_results_processed.csv",
    "local_full_summary_md": "benchmark/results/full_results_processed.summary.md",
    "eight_gpu_csv": "benchmark/results/8gpu_parallel/e2e_8gpu_merged.csv",
    "eight_gpu_summary_md": "benchmark/results/8gpu_parallel/e2e_8gpu_summary.md",
    "eight_gpu_failed_tasks_analysis_md": "benchmark/results/8gpu_parallel/failed_tasks_analysis.md",
    "eight_gpu_artifact_integrity_report_md": "benchmark/results/8gpu_parallel/artifact_integrity_report.md",
    "pure_vllm_compare_csv": "benchmark/results/single_card_compare/pure_vllm_endpoint_compare.csv",
    "single_card_concurrency_csv": "benchmark/results/single_card_compare/single_card_concurrency_summary.csv",
    "single_card_concurrency_md": "benchmark/results/single_card_compare/single_card_concurrency_summary.md",
    "vllm_sweep_csv": "benchmark/results/single_card_compare/vllm_sweep_detail.csv",
    "vllm_sweep_md": "benchmark/results/single_card_compare/vllm_sweep_summary.md",
    "vram_stress_md": "benchmark/results/vram_stress/vram_stress_summary.md",
    "vram_stress_detail_json": "benchmark/results/vram_stress/vram_stress_detail.json",
    "rocm_env_json": "benchmark/results/rocm_env.json",
    "remote_env_preflight_json": "benchmark/results/remote_env_preflight.json",
    "remote_env_preflight_md": "benchmark/results/remote_env_preflight.md",
    "platform_compare_rocm_h100_json": "benchmark/results/platform_compare/rocm_vs_h100_summary.json",
    "platform_compare_rocm_h100_md": "benchmark/results/platform_compare/rocm_vs_h100_summary.md",
    "platform_compare_table_md": "docs/tables/table_rocm_vs_h100.md",
    "platform_compare_report_md": "docs/paper_assets/platform_comparison_report.md",
    "platform_figures_md": "docs/paper_assets/platform_figures.md",
    "model_parallel_result_index_json": "benchmark/results/model_parallel/model_parallel_result_index.json",
    "model_parallel_result_index_md": "benchmark/results/model_parallel/model_parallel_result_index.md",
    "model_parallel_tp_dp_comparison_json": "benchmark/results/model_parallel/tp_dp_comparison_summary.json",
    "model_parallel_tp_dp_comparison_md": "benchmark/results/model_parallel/tp_dp_comparison_summary.md",
    "model_parallel_experiment_matrix_md": "benchmark/results/model_parallel/experiment_matrix.md",
    "model_parallel_tp_vs_dp_table_md": "docs/tables/table_tp_vs_dp.md",
    "model_parallel_feasibility_table_md": "docs/tables/table_model_parallel_feasibility.md",
    "model_parallel_hybrid_table_md": "docs/tables/table_hybrid_tp_dp.md",
    "model_parallel_report_md": "docs/paper_assets/model_parallel_report.md",
    "failed_tasks_analysis_md": "benchmark/results/failed_tasks_analysis.md",
    "artifact_integrity_report_md": "benchmark/results/artifact_integrity_report.md",
    "profile_bottleneck_md": "benchmark/results/profile/profile_bottleneck_report.md",
    "agent_stage_breakdown_csv": "benchmark/results/profile/agent_stage_breakdown.csv",
    "profile_run_summary_json": "benchmark/results/profile/profile_run_summary.json",
    "profile_tool_snapshots_json": "benchmark/results/profile/tool_snapshots.json",
    "profile_amd_smi_samples_csv": "benchmark/results/profile/amd_smi_samples.csv",
    "lora_smoke_summary_md": "benchmark/results/training/lora_smoke_summary.md",
    "maxsim_summary_md": "benchmark/results/maxsim/maxsim_summary.md",
    "maxsim_benchmark_csv": "benchmark/results/maxsim/maxsim_benchmark.csv",
    "maxsim_detail_json": "benchmark/results/maxsim/maxsim_benchmark_detail.json",
    "maxsim_hip_build_log": "extensions/maxsim_hip/build/build.log",
    "maxsim_hip_run_log": "extensions/maxsim_hip/build/run.log",
    "vllm_startup_log": "logs/vllm_startup.log",
}


PREVIOUS_OBSERVED_RESULTS = {
    "environment": {
        "torch": "2.9.1+rocm7.12.0rc1",
        "torch.version.hip": "7.12.60610-2bd1678d3d",
        "vllm": "0.16.1.dev10+g11515110f.d20260323",
        "ray": "2.55.1",
        "transformers": "4.57.6",
    },
    "single_card_agent": {
        "tasks": 50,
        "passed": 47,
        "pass_rate": 0.94,
        "mean_latency_s": 86.82,
        "mean_tokens_per_second": 12.56,
        "mean_repair_rounds": 0.34,
    },
    "single_card_concurrency": {
        "2_requests_speedup": 1.9133,
        "4_requests_speedup": 1.9627,
        "8_requests_speedup": 1.9555,
        "sequential_tokens_per_second": 13.30,
        "concurrent_tokens_per_second": 26.01,
    },
    "eight_gpu_parallel": {
        "tasks": 50,
        "passed": 45,
        "pass_rate": 0.90,
        "wall_time_s": 823.0,
        "single_card_estimated_wall_time_s": 4340.8059,
        "estimated_speedup": 5.2744,
        "aggregate_output_tokens_per_second": 53.0802,
    },
}


def read_csv_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"rows": 0}

    def number(key: str) -> list[float]:
        vals = []
        for row in rows:
            try:
                vals.append(float(row.get(key) or 0))
            except ValueError:
                pass
        return vals

    passed = sum(1 for row in rows if str(row.get("passed", "")).lower() == "true")
    latencies = number("latency_s")
    tokens = number("tokens_per_second")
    return {
        "rows": len(rows),
        "passed": passed,
        "pass_rate": passed / max(len(rows), 1),
        "mean_latency_s": round(sum(latencies) / max(len(latencies), 1), 4) if latencies else None,
        "mean_tokens_per_second": round(sum(tokens) / max(len(tokens), 1), 4) if tokens else None,
    }


def read_json_safely(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def collect_inference_accel_runs(root: Path) -> list[dict[str, Any]]:
    base = root / "benchmark/results/inference_accel"
    if not base.exists():
        return []
    runs = []
    for run_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        summary_csv = run_dir / "inference_accel_summary.csv"
        summary_md = run_dir / "inference_accel_summary.md"
        summary_json = read_json_safely(run_dir / "inference_accel_summary.json")
        rows = summary_json.get("rows", []) if isinstance(summary_json.get("rows"), list) else []
        available_profiles = [str(row.get("profile", "")) for row in rows if isinstance(row, dict)]
        runs.append(
            {
                "path": str(run_dir.relative_to(root)),
                "summary_csv": str(summary_csv.relative_to(root)) if summary_csv.exists() else "",
                "summary_md": str(summary_md.relative_to(root)) if summary_md.exists() else "",
                "profiles": available_profiles,
                "status": "available" if summary_csv.exists() or summary_md.exists() else "missing summary, need rerun",
            }
        )
    return runs


def collect_8gpu_accel_runs(root: Path) -> list[dict[str, Any]]:
    result_root = root / "benchmark/results"
    if not result_root.exists():
        return []
    runs = []
    for run_dir in sorted(result_root.glob("8gpu_parallel_14b_full50_accel_*")):
        if not run_dir.is_dir():
            continue
        summary = read_json_safely(run_dir / "e2e_8gpu_summary.json")
        runs.append(
            {
                "path": str(run_dir.relative_to(root)),
                "tasks": summary.get("tasks", ""),
                "passed": summary.get("passed", ""),
                "pass_rate": summary.get("pass_rate", ""),
                "wall_time_s": summary.get("wall_time_s", ""),
                "estimated_task_parallel_speedup": summary.get("estimated_task_parallel_speedup", ""),
                "artifact_report": str((run_dir / "artifact_integrity_report.md").relative_to(root))
                if (run_dir / "artifact_integrity_report.md").exists()
                else "",
                "status": "available" if summary else "missing summary, need rerun",
            }
        )
    return runs


def collect(root: Path) -> dict[str, Any]:
    files = {}
    for name, rel in EVIDENCE_FILES.items():
        path = root / rel
        item: dict[str, Any] = {
            "path": rel,
            "exists": path.exists(),
            "status": "available" if path.exists() else "missing, need rerun",
        }
        if path.exists():
            item["size_bytes"] = path.stat().st_size
            if path.suffix.lower() == ".csv":
                item["summary"] = read_csv_summary(path)
            elif path.suffix.lower() == ".json":
                try:
                    item["json_keys"] = sorted(json.loads(path.read_text(encoding="utf-8")).keys())
                except Exception as exc:
                    item["warning"] = f"failed to parse json: {exc}"
        files[name] = item

    gpu_logs: list[Path] = []
    for log_dir in [
        root / "benchmark/results/gpu_logs",
        root / "benchmark/results/8gpu_parallel/logs",
        root / "logs",
    ]:
        if log_dir.exists():
            gpu_logs.extend(sorted(log_dir.glob("*")))
    return {
        "schema": "rocm_result_inventory_v1",
        "project_root": str(root),
        "previous_observed_results": PREVIOUS_OBSERVED_RESULTS,
        "evidence_files": files,
        "inference_accel_runs": collect_inference_accel_runs(root),
        "eight_gpu_accel_full50_runs": collect_8gpu_accel_runs(root),
        "gpu_log_files": [str(p.relative_to(root)) for p in gpu_logs if p.is_file()],
        "missing": [name for name, item in files.items() if not item["exists"]],
    }


def to_markdown(inventory: dict[str, Any]) -> str:
    lines = [
        "# ROCm Result Inventory",
        "",
        "This inventory separates previous observed results from reproduced evidence files.",
        "",
        "## Evidence Files",
        "",
        "| Name | Status | Path | Summary |",
        "|---|---|---|---|",
    ]
    for name, item in inventory["evidence_files"].items():
        summary = ""
        if item.get("summary"):
            s = item["summary"]
            summary = f"rows={s.get('rows')}, pass_rate={s.get('pass_rate', 0):.2%}"
        lines.append(f"| {name} | {item['status']} | `{item['path']}` | {summary} |")

    lines.extend([
        "",
        "## Missing Evidence",
        "",
    ])
    if inventory["missing"]:
        lines.extend(f"- {name}: missing, need rerun" for name in inventory["missing"])
    else:
        lines.append("- none")

    lines.extend([
        "",
        "## Inference Acceleration Runs",
        "",
        "| Path | Status | Profiles | Summary |",
        "|---|---|---|---|",
    ])
    accel_runs = inventory.get("inference_accel_runs", [])
    if accel_runs:
        for run in accel_runs:
            profiles = ", ".join(run.get("profiles", []))
            summary = run.get("summary_md") or run.get("summary_csv") or ""
            lines.append(f"| `{run['path']}` | {run['status']} | {profiles} | `{summary}` |")
    else:
        lines.append("| - | missing, need rerun | - | - |")

    lines.extend([
        "",
        "## 8GPU Accelerated Full50 Runs",
        "",
        "| Path | Status | Tasks | Passed | Pass rate | Wall time s | Artifact report |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    full50_runs = inventory.get("eight_gpu_accel_full50_runs", [])
    if full50_runs:
        for run in full50_runs:
            pass_rate = run.get("pass_rate", "")
            if isinstance(pass_rate, (float, int)):
                pass_rate = f"{pass_rate:.2%}"
            lines.append(
                f"| `{run['path']}` | {run['status']} | {run.get('tasks', '')} | {run.get('passed', '')} | "
                f"{pass_rate} | {run.get('wall_time_s', '')} | `{run.get('artifact_report', '')}` |"
            )
    else:
        lines.append("| - | missing, need rerun | - | - | - | - | - |")

    lines.extend([
        "",
        "## Previous Observed Results",
        "",
        "These values are historical observations only. They must be reproduced before being used as final competition evidence.",
        "",
        "```json",
        json.dumps(inventory["previous_observed_results"], ensure_ascii=False, indent=2),
        "```",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-json", default="benchmark/results/rocm_result_inventory.json")
    parser.add_argument("--output-md", default="benchmark/results/rocm_result_inventory.md")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    inventory = collect(root)
    out_json = root / args.output_json
    out_md = root / args.output_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(inventory), encoding="utf-8")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
