"""Prepare ROCm 14B remote evidence for publication-style plotting.

This script only reads completed remote ROCm artifacts. It does not start
models, touch ROCm devices, or run benchmarks.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "analysis" / "rocm_14b_remote_results" / "raw_extracted" / "benchmark" / "results"
DEFAULT_OUTPUT = ROOT / "analysis" / "rocm_14b_remote_results" / "plot_data"


SERVING_KEYS = [
    "experiment",
    "parallel_mode",
    "platform",
    "backend",
    "model",
    "dtype",
    "num_gpus",
    "tp_size",
    "dp_workers",
    "max_model_len",
    "max_num_seqs",
    "num_requests",
    "concurrency",
    "max_tokens",
    "wall_time_s",
    "mean_latency_s",
    "p50_latency_s",
    "p90_latency_s",
    "p99_latency_s",
    "aggregate_output_tokens_per_second",
    "success_rate",
    "failed_count",
    "speedup_vs_single_latency",
    "throughput_gain_vs_single",
    "evidence_status",
    "source_file",
]


def read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fields: list[str] = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
        fieldnames = fields
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: safe_cell(row.get(k, "")) for k in fieldnames})


def safe_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def to_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "pass", "passed"}:
        return True
    if text in {"false", "0", "no", "n", "fail", "failed"}:
        return False
    return None


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = (len(ordered) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def round4(value: Any) -> Any:
    num = to_float(value)
    if num is None:
        return value if value is not None else ""
    return round(num, 4)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def flatten_summary(summary: dict[str, Any], experiment: str, mode: str, source: Path) -> dict[str, Any]:
    row = {key: "" for key in SERVING_KEYS}
    row.update(
        {
            "experiment": experiment,
            "parallel_mode": mode,
            "platform": summary.get("platform", "rocm_remote"),
            "backend": summary.get("backend", ""),
            "model": summary.get("model", "Qwen2.5-14B-Instruct"),
            "dtype": summary.get("dtype", ""),
            "num_gpus": "",
            "tp_size": summary.get("tp_size", ""),
            "dp_workers": "",
            "max_model_len": summary.get("max_model_len", ""),
            "max_num_seqs": summary.get("max_num_seqs", ""),
            "num_requests": summary.get("num_requests", summary.get("tasks", "")),
            "concurrency": summary.get("concurrency", ""),
            "max_tokens": summary.get("max_tokens", ""),
            "wall_time_s": summary.get("wall_time_s", ""),
            "mean_latency_s": summary.get("mean_latency_s", ""),
            "p50_latency_s": summary.get("p50_latency_s", ""),
            "p90_latency_s": summary.get("p90_latency_s", ""),
            "p99_latency_s": summary.get("p99_latency_s", ""),
            "aggregate_output_tokens_per_second": summary.get("aggregate_output_tokens_per_second", ""),
            "success_rate": summary.get("success_rate", summary.get("pass_rate", "")),
            "failed_count": summary.get("failed_count", ""),
            "evidence_status": summary.get("evidence_status", "available"),
            "source_file": rel(source),
        }
    )
    if summary.get("tp_size"):
        row["num_gpus"] = summary.get("tp_size")
    if summary.get("workers"):
        row["num_gpus"] = summary.get("workers")
        row["dp_workers"] = summary.get("workers")
    return row


def collect_serving_summaries(input_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    single_path = input_dir / "platform_compare" / "rocm_14b_single_gpu_baseline" / "rocm_AMD-single-card_short_hls_summary.json"
    single = read_json(single_path)
    if isinstance(single, dict):
        row = flatten_summary(single, "single_gpu_baseline", "single_gpu", single_path)
        row["num_gpus"] = 1
        rows.append(row)

    for path in sorted((input_dir / "model_parallel").glob("qwen14b_tp*_single_task_summary.json")):
        data = read_json(path)
        if isinstance(data, dict):
            rows.append(flatten_summary(data, f"tp{data.get('tp_size')}_single_task", "tensor_parallel", path))

    for path in sorted((input_dir / "model_parallel").glob("qwen14b_tp*_matrix_summary.json")):
        data = read_json(path)
        if isinstance(data, dict):
            rows.append(flatten_summary(data, f"tp{data.get('tp_size')}_matrix", "tensor_parallel", path))

    dp8_path = input_dir / "8gpu_parallel" / "e2e_8gpu_summary.json"
    dp8 = read_json(dp8_path)
    if isinstance(dp8, dict):
        row = flatten_summary(dp8, "dp8_agent_benchmark", "data_parallel_agent", dp8_path)
        row["failed_count"] = (to_float(row.get("num_requests")) or 0) - (to_float(dp8.get("passed")) or 0)
        row["evidence_status"] = "available"
        rows.append(row)

    single_latency = next((to_float(r.get("mean_latency_s")) for r in rows if r["experiment"] == "single_gpu_baseline"), None)
    single_tps = next((to_float(r.get("aggregate_output_tokens_per_second")) for r in rows if r["experiment"] == "single_gpu_baseline"), None)
    for row in rows:
        latency = to_float(row.get("mean_latency_s"))
        tps = to_float(row.get("aggregate_output_tokens_per_second"))
        row["speedup_vs_single_latency"] = round4(single_latency / latency) if single_latency and latency else ""
        row["throughput_gain_vs_single"] = round4(tps / single_tps) if single_tps and tps else ""
        for key in SERVING_KEYS:
            row[key] = round4(row.get(key, ""))
    return rows


def normalize_dp_tasks(input_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sources = [
        ("dp8_current", input_dir / "8gpu_parallel" / "e2e_8gpu_merged.csv"),
        ("dp8_max256_success_snapshot", input_dir / "8gpu_parallel" / "dp8_max256_success_snapshot" / "e2e_8gpu_merged_max256.csv"),
        ("dp8_max256_final_snapshot", input_dir / "8gpu_parallel" / "dp8_max256_final_snapshot" / "e2e_8gpu_merged_max256_final.csv"),
        ("dp8_max512_snapshot", input_dir / "8gpu_parallel" / "dp8_max512_snapshot" / "e2e_8gpu_merged_max512.csv"),
    ]
    task_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for variant, path in sources:
        rows = read_csv(path)
        if not rows:
            continue
        for row in rows:
            out = dict(row)
            out["variant"] = variant
            out["source_file"] = rel(path)
            out["passed_numeric"] = 1 if to_bool(row.get("passed")) else 0
            for key in ["latency_s", "generation_latency_s", "retrieval_latency_s", "verify_latency_s", "repair_rounds", "input_tokens", "output_tokens", "tokens_per_second"]:
                out[key] = round4(row.get(key))
            task_rows.append(out)

        latencies = [x for x in (to_float(r.get("latency_s")) for r in rows) if x is not None]
        gen_latencies = [x for x in (to_float(r.get("generation_latency_s")) for r in rows) if x is not None]
        tps_values = [x for x in (to_float(r.get("tokens_per_second")) for r in rows) if x is not None]
        passed = sum(1 for r in rows if to_bool(r.get("passed")))
        summary_rows.append(
            {
                "variant": variant,
                "tasks": len(rows),
                "passed": passed,
                "pass_rate": round4(passed / len(rows) if rows else None),
                "mean_latency_s": round4(statistics.mean(latencies) if latencies else None),
                "p50_latency_s": round4(percentile(latencies, 0.50)),
                "p90_latency_s": round4(percentile(latencies, 0.90)),
                "mean_generation_latency_s": round4(statistics.mean(gen_latencies) if gen_latencies else None),
                "mean_tokens_per_second": round4(statistics.mean(tps_values) if tps_values else None),
                "sum_latency_s_serial_estimate": round4(sum(latencies) if latencies else None),
                "source_file": rel(path),
            }
        )
    return task_rows, summary_rows


def summarize_vllm_sweep(input_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source = input_dir / "vllm_sweep" / "vllm_sweep_results.csv"
    rows = read_csv(source)
    normalized: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        out = dict(row)
        out["ok_numeric"] = 1 if to_bool(row.get("ok")) else 0
        out["source_file"] = rel(source)
        for key in ["concurrency", "max_tokens", "request_id", "latency_s", "prompt_tokens", "output_tokens", "tokens_per_second"]:
            out[key] = round4(row.get(key))
        normalized.append(out)
        groups.setdefault((row.get("case_id", ""), row.get("concurrency", ""), row.get("max_tokens", "")), []).append(row)

    summary: list[dict[str, Any]] = []
    for (case_id, concurrency, max_tokens), items in groups.items():
        latencies = [x for x in (to_float(r.get("latency_s")) for r in items) if x is not None]
        output_tokens = [x for x in (to_float(r.get("output_tokens")) for r in items) if x is not None]
        ok_count = sum(1 for r in items if to_bool(r.get("ok")))
        wall = max(latencies) if latencies else None
        summary.append(
            {
                "case_id": case_id,
                "concurrency": round4(concurrency),
                "max_tokens": round4(max_tokens),
                "requests": len(items),
                "success_rate": round4(ok_count / len(items) if items else None),
                "mean_latency_s": round4(statistics.mean(latencies) if latencies else None),
                "p50_latency_s": round4(percentile(latencies, 0.50)),
                "p90_latency_s": round4(percentile(latencies, 0.90)),
                "wall_time_estimate_s": round4(wall),
                "aggregate_output_tokens_per_second": round4(sum(output_tokens) / wall if output_tokens and wall else None),
                "source_file": rel(source),
            }
        )
    summary.sort(key=lambda r: (to_float(r.get("max_tokens")) or 0, to_float(r.get("concurrency")) or 0))
    return normalized, summary


def parse_vram_stats(text: str) -> dict[str, Any]:
    if not text:
        return {}
    used_values = [int(x) for x in re.findall(r"USED_VRAM:\s*(\d+)\s*MB", text)]
    total_values = [int(x) for x in re.findall(r"TOTAL_VRAM:\s*(\d+)\s*MB", text)]
    gfx_values = [int(x) for x in re.findall(r"GFX_ACTIVITY:\s*(\d+)\s*%", text)]
    power_values = [int(x) for x in re.findall(r"SOCKET_POWER:\s*(\d+)\s*W", text)]
    return {
        "used_vram_mb_max": max(used_values) if used_values else "",
        "used_vram_mb_mean": round4(statistics.mean(used_values) if used_values else None),
        "total_vram_mb_max": max(total_values) if total_values else "",
        "gfx_activity_pct_max": max(gfx_values) if gfx_values else "",
        "socket_power_w_max": max(power_values) if power_values else "",
    }


def normalize_vram(input_dir: Path) -> list[dict[str, Any]]:
    sources = [
        ("short_context", input_dir / "vram_stress" / "vram_stress_detail.json"),
        ("long_context", input_dir / "vram_stress_long_context" / "vram_stress_detail.json"),
    ]
    out: list[dict[str, Any]] = []
    for variant, path in sources:
        data = read_json(path)
        if not isinstance(data, list):
            continue
        for case in data:
            results = case.get("results") or []
            ok_count = sum(1 for r in results if r.get("ok"))
            latencies = [x for x in (to_float(r.get("latency_s")) for r in results) if x is not None]
            before = parse_vram_stats((case.get("amd_smi_before") or {}).get("stdout", ""))
            after = parse_vram_stats((case.get("amd_smi_after") or {}).get("stdout", ""))
            row = {
                "variant": variant,
                "case_id": case.get("case_id", ""),
                "concurrency": round4(case.get("concurrency")),
                "prompt_words": round4(case.get("prompt_words")),
                "max_tokens": round4(case.get("max_tokens")),
                "elapsed_s": round4(case.get("elapsed_s")),
                "requests": case.get("total", len(results)),
                "success": case.get("success", ok_count),
                "success_rate": round4(ok_count / len(results) if results else case.get("success")),
                "mean_latency_s": round4(statistics.mean(latencies) if latencies else None),
                "p90_latency_s": round4(percentile(latencies, 0.90)),
                "output_tokens_total": round4(sum(to_float(r.get("output_tokens")) or 0 for r in results)),
                "error_sample": next((r.get("error", "") for r in results if r.get("error")), ""),
                "source_file": rel(path),
            }
            for prefix, stats in [("before", before), ("after", after)]:
                for key, value in stats.items():
                    row[f"{prefix}_{key}"] = value
            out.append(row)
    return out


def normalize_profile(input_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    stage_path = input_dir / "profile" / "agent_stage_breakdown.csv"
    stage_rows = []
    for row in read_csv(stage_path):
        stage_rows.append(
            {
                "stage": row.get("stage", ""),
                "mean_s": round4(row.get("mean_s")),
                "total_s": round4(row.get("total_s")),
                "share": round4(row.get("share")),
                "source_file": rel(stage_path),
            }
        )

    gpu_path = input_dir / "profile" / "amd_smi_samples.csv"
    gpu_rows = []
    for row in read_csv(gpu_path):
        stats = parse_vram_stats(row.get("stdout", ""))
        out = {
            "timestamp": row.get("timestamp", ""),
            "available": row.get("available", ""),
            "returncode": row.get("returncode", ""),
            "source_file": rel(gpu_path),
        }
        out.update(stats)
        gpu_rows.append(out)
    return stage_rows, gpu_rows


def normalize_failed_tasks(input_dir: Path) -> list[dict[str, Any]]:
    sources = [
        ("dp8_current", input_dir / "8gpu_parallel" / "failed_tasks.csv"),
        ("dp8_analysis", input_dir / "8gpu_parallel" / "failed_tasks_analysis.csv"),
        ("profile", input_dir / "profile" / "failed_tasks.csv"),
        ("model_parallel", input_dir / "model_parallel" / "failed_tasks.csv"),
    ]
    rows: list[dict[str, Any]] = []
    for variant, path in sources:
        for row in read_csv(path):
            out = dict(row)
            out["variant"] = variant
            out["source_file"] = rel(path)
            rows.append(out)
    return rows


def build_manifest(input_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        entry = {
            "source_file": rel(path),
            "suffix": suffix,
            "size_bytes": path.stat().st_size,
            "used_by_plot_data": "yes" if suffix in {".csv", ".json", ".md"} else "supporting",
            "record_count": "",
            "top_level_type": "",
        }
        if suffix == ".csv":
            try:
                entry["record_count"] = len(read_csv(path))
                entry["top_level_type"] = "csv"
            except Exception as exc:  # pragma: no cover - best effort inventory
                entry["top_level_type"] = f"csv_error:{exc}"
        elif suffix == ".json":
            try:
                data = read_json(path)
                entry["top_level_type"] = type(data).__name__
                if isinstance(data, list):
                    entry["record_count"] = len(data)
                elif isinstance(data, dict):
                    entry["record_count"] = len(data)
            except Exception as exc:  # pragma: no cover
                entry["top_level_type"] = f"json_error:{exc}"
        rows.append(entry)
    return rows


def build_overview(input_dir: Path, serving: list[dict[str, Any]], dp8_summary: list[dict[str, Any]], vram: list[dict[str, Any]]) -> list[dict[str, Any]]:
    preflight = read_json(input_dir / "remote_env_preflight.json") or {}
    torch_info = preflight.get("torch", {}) if isinstance(preflight, dict) else {}
    model_info = preflight.get("model", {}) if isinstance(preflight, dict) else {}
    rows = [
        {"section": "environment", "metric": "rocm_torch_version", "value": torch_info.get("version", ""), "unit": "", "source": "remote_env_preflight.json"},
        {"section": "environment", "metric": "hip_version", "value": torch_info.get("hip", ""), "unit": "", "source": "remote_env_preflight.json"},
        {"section": "environment", "metric": "gpu_count", "value": torch_info.get("device_count", ""), "unit": "GPU", "source": "remote_env_preflight.json"},
        {"section": "environment", "metric": "gpu_memory_per_card", "value": (torch_info.get("devices") or [{}])[0].get("total_memory_gib", ""), "unit": "GiB", "source": "remote_env_preflight.json"},
        {"section": "model", "metric": "model_name", "value": model_info.get("path", "Qwen2.5-14B-Instruct"), "unit": "", "source": "remote_env_preflight.json"},
        {"section": "model", "metric": "model_files_size", "value": model_info.get("listed_size_gib", ""), "unit": "GiB", "source": "remote_env_preflight.json"},
    ]
    for row in serving:
        rows.append({"section": "serving", "metric": f"{row['experiment']}_mean_latency", "value": row.get("mean_latency_s", ""), "unit": "s", "source": row.get("source_file", "")})
        rows.append({"section": "serving", "metric": f"{row['experiment']}_tokens_per_second", "value": row.get("aggregate_output_tokens_per_second", ""), "unit": "tok/s", "source": row.get("source_file", "")})
        rows.append({"section": "serving", "metric": f"{row['experiment']}_success_rate", "value": row.get("success_rate", ""), "unit": "ratio", "source": row.get("source_file", "")})
    for row in dp8_summary:
        rows.append({"section": "agent_dp8", "metric": f"{row['variant']}_pass_rate", "value": row.get("pass_rate", ""), "unit": "ratio", "source": row.get("source_file", "")})
    if vram:
        max_prompt = max((to_float(r.get("prompt_words")) or 0 for r in vram), default="")
        rows.append({"section": "vram", "metric": "max_prompt_words_tested", "value": max_prompt, "unit": "words", "source": "vram_stress_detail.json"})
    return rows


def write_figure_plan(output_dir: Path) -> None:
    text = """# ROCm 14B Figure Plan

This folder contains normalized data tables for Python plotting. The intent is to
support clean, publication-style figures without re-reading raw remote logs.

## Main Figures

1. System evidence overview
   - Use: `overview_metrics.csv`, `model_serving_summary.csv`
   - Message: remote ROCm environment, 8 GPUs, Qwen2.5-14B, vLLM/ROCm stack, evidence is reproducible.

2. 14B serving scaling on ROCm
   - Use: `model_serving_summary.csv`, `tp_scaling.csv`
   - Plot: bar/line for mean latency and aggregate tokens/s across single GPU, TP2, TP4, TP8.
   - Message: tensor parallelism changes latency/throughput under ROCm; TP8 gives the strongest single-request latency.

3. 8-GPU agent batch execution
   - Use: `dp8_tasks.csv`, `dp8_summary.csv`
   - Plot: latency distribution by task type, pass/fail strip plot, and pass-rate bar.
   - Message: the project is not only a chat UI; it runs a verifiable FPGA/HLS benchmark pipeline.

4. vLLM request sweep
   - Use: `vllm_sweep.csv`, `vllm_sweep_summary.csv`
   - Plot: concurrency/max_tokens heatmap or grouped bars for throughput and latency.
   - Message: ROCm/vLLM serving behavior is measured systematically.

5. VRAM and long-context boundary
   - Use: `vram_stress.csv`
   - Plot: prompt_words x concurrency grid, colored by success/latency/VRAM.
   - Message: W7900-class 48 GB memory is directly reflected in context and serving boundary tests.

## Supplementary Figures

- Stage breakdown: `profile_stage_breakdown.csv`
- GPU sampling: `gpu_samples.csv`
- Failure taxonomy: `failed_tasks.csv`
- Source inventory: `manifest.csv`

## Plotting Notes

- Avoid overclaiming missing metrics. Empty cells mean the raw remote artifact did not contain that field.
- Prefer measured rows over derived rows in the main figures.
- For Nature-like plots, use muted categorical colors, thin axes, direct labels, and one clear claim per panel.
"""
    (output_dir / "figure_plan.md").write_text(text, encoding="utf-8")


def write_plot_config(output_dir: Path) -> None:
    config = {
        "style_name": "nature_like_rocm_fpga",
        "font_family": "Arial",
        "figure_sizes_in": {
            "single_column": [3.54, 2.4],
            "double_column": [7.2, 4.2],
            "wide": [7.2, 5.0],
        },
        "colors": {
            "single_gpu": "#4C78A8",
            "tensor_parallel": "#F58518",
            "data_parallel": "#54A24B",
            "success": "#2CA02C",
            "failure": "#D62728",
            "neutral": "#6B7280",
            "rocm_accent": "#ED1C24",
        },
        "matplotlib_rc": {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        },
    }
    (output_dir / "plot_config_nature.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    input_dir = DEFAULT_INPUT
    output_dir = DEFAULT_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)

    serving = collect_serving_summaries(input_dir)
    dp8_tasks, dp8_summary = normalize_dp_tasks(input_dir)
    vllm_rows, vllm_summary = summarize_vllm_sweep(input_dir)
    vram_rows = normalize_vram(input_dir)
    stage_rows, gpu_rows = normalize_profile(input_dir)
    failed_rows = normalize_failed_tasks(input_dir)
    manifest = build_manifest(input_dir)
    overview = build_overview(input_dir, serving, dp8_summary, vram_rows)

    write_csv(output_dir / "manifest.csv", manifest)
    write_csv(output_dir / "overview_metrics.csv", overview)
    write_csv(output_dir / "model_serving_summary.csv", serving, SERVING_KEYS)
    tp_rows = [r for r in serving if r.get("parallel_mode") == "tensor_parallel"]
    write_csv(output_dir / "tp_scaling.csv", tp_rows, SERVING_KEYS)
    write_csv(output_dir / "dp8_tasks.csv", dp8_tasks)
    write_csv(output_dir / "dp8_summary.csv", dp8_summary)
    write_csv(output_dir / "vllm_sweep.csv", vllm_rows)
    write_csv(output_dir / "vllm_sweep_summary.csv", vllm_summary)
    write_csv(output_dir / "vram_stress.csv", vram_rows)
    write_csv(output_dir / "profile_stage_breakdown.csv", stage_rows)
    write_csv(output_dir / "gpu_samples.csv", gpu_rows)
    write_csv(output_dir / "failed_tasks.csv", failed_rows)
    write_figure_plan(output_dir)
    write_plot_config(output_dir)

    summary = {
        "input_dir": rel(input_dir),
        "output_dir": rel(output_dir),
        "tables": {
            "manifest": len(manifest),
            "overview_metrics": len(overview),
            "model_serving_summary": len(serving),
            "tp_scaling": len(tp_rows),
            "dp8_tasks": len(dp8_tasks),
            "dp8_summary": len(dp8_summary),
            "vllm_sweep": len(vllm_rows),
            "vllm_sweep_summary": len(vllm_summary),
            "vram_stress": len(vram_rows),
            "profile_stage_breakdown": len(stage_rows),
            "gpu_samples": len(gpu_rows),
            "failed_tasks": len(failed_rows),
        },
    }
    (output_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
