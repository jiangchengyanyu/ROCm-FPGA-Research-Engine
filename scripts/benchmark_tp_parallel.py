"""Benchmark tensor-parallel or hybrid vLLM endpoints.

This script is safe to run locally against an unavailable endpoint. It writes
structured failure evidence instead of crashing, while real ROCm evidence should
only be produced on the remote ROCm platform.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any

import httpx


PROMPTS = {
    "short_hls": "Explain why Vitis HLS PIPELINE can reduce loop initiation interval and name one verifier check.",
    "code_generation": (
        "Generate a Vitis HLS C++ vector-add top function with m_axi interfaces for input/output arrays, "
        "s_axilite control ports, and a PIPELINE pragma inside the main loop. Explain the resource/throughput tradeoff."
    ),
    "long_doc_qa": (
        "You are an FPGA/HLS design assistant. Discuss memory banking, ARRAY_PARTITION, DATAFLOW, stream depth, "
        "interface pragmas, loop-carried dependencies, and repair strategies for II=1 failures. "
        + "Evidence context: UG1399 HLS optimization and Vitis examples. " * 180
    ),
}

DETAIL_FIELDS = [
    "request_id",
    "prompt_type",
    "prompt_tokens_est",
    "output_tokens_est",
    "latency_s",
    "success",
    "error",
]


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "unknown"


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return round(ordered[idx], 4)


async def call_once(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    prompt_type: str,
    max_tokens: int,
    request_id: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    prompt_est = estimate_tokens(prompt)
    try:
        response = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        output_tokens = usage.get("completion_tokens") or estimate_tokens(content)
        return {
            "request_id": request_id,
            "prompt_type": prompt_type,
            "prompt_tokens_est": usage.get("prompt_tokens") or prompt_est,
            "output_tokens_est": output_tokens,
            "latency_s": round(time.perf_counter() - start, 4),
            "success": True,
            "error": "",
        }
    except Exception as exc:
        return {
            "request_id": request_id,
            "prompt_type": prompt_type,
            "prompt_tokens_est": prompt_est,
            "output_tokens_est": 0,
            "latency_s": round(time.perf_counter() - start, 4),
            "success": False,
            "error": repr(exc)[:1200],
        }


async def run_requests(args: argparse.Namespace, prompt: str) -> list[dict[str, Any]]:
    limits = httpx.Limits(max_connections=max(args.concurrency, 1), max_keepalive_connections=max(args.concurrency, 1))
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        rows: list[dict[str, Any]] = []
        for offset in range(0, args.num_requests, args.concurrency):
            batch = []
            for request_id in range(offset, min(offset + args.concurrency, args.num_requests)):
                batch.append(call_once(client, args.base_url, args.model, prompt, args.prompt_type, args.max_tokens, request_id))
            rows.extend(await asyncio.gather(*batch))
        return rows


def write_detail_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in DETAIL_FIELDS})


def build_summary(args: argparse.Namespace, rows: list[dict[str, Any]], wall_time_s: float, detail_path: Path) -> dict[str, Any]:
    successes = [row for row in rows if row.get("success") is True]
    failures = [row for row in rows if row.get("success") is not True]
    latencies = [float(row.get("latency_s") or 0.0) for row in successes]
    output_tokens = sum(float(row.get("output_tokens_est") or 0.0) for row in successes)
    endpoint_unavailable = bool(rows) and not successes
    return {
        "schema": "model_parallel_tp_summary_v1",
        "platform": args.platform,
        "backend": args.backend,
        "mode": args.mode,
        "model": args.model,
        "model_key": args.model_key,
        "model_size_label": args.model_size_label,
        "dtype": args.dtype,
        "tp_size": args.tp_size,
        "dp_groups": args.dp_groups,
        "gpu_list": args.gpu_list,
        "base_url": args.base_url,
        "prompt_type": args.prompt_type,
        "num_requests": args.num_requests,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "wall_time_s": round(wall_time_s, 4),
        "mean_latency_s": round(statistics.mean(latencies), 4) if latencies else None,
        "p50_latency_s": percentile(latencies, 0.50),
        "p90_latency_s": percentile(latencies, 0.90),
        "p99_latency_s": percentile(latencies, 0.99),
        "aggregate_output_tokens_per_second": round(output_tokens / wall_time_s, 4) if wall_time_s > 0 else None,
        "success_rate": len(successes) / max(len(rows), 1),
        "failed_count": len(failures),
        "evidence_status": "endpoint_unavailable" if endpoint_unavailable else "available",
        "detail_csv": str(detail_path),
        "error_sample": failures[0].get("error", "") if failures else "",
    }


def write_summary(summary_json: Path, summary_md: Path, summary: dict[str, Any]) -> None:
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Model Parallel Endpoint Summary",
        "",
        f"- Evidence status: {summary['evidence_status']}",
        f"- Mode: {summary['mode']}",
        f"- Model: {summary['model']}",
        f"- Model key: {summary['model_key']}",
        f"- Model size label: {summary['model_size_label']}",
        f"- TP size: {summary['tp_size']}",
        f"- DP groups: {summary['dp_groups']}",
        f"- GPU list: {summary['gpu_list']}",
        f"- Base URL: {summary['base_url']}",
        f"- Prompt type: {summary['prompt_type']}",
        f"- Requests: {summary['num_requests']}",
        f"- Concurrency: {summary['concurrency']}",
        f"- Success rate: {summary['success_rate']:.2%}",
        f"- Mean latency: {summary['mean_latency_s']}",
        f"- P90 latency: {summary['p90_latency_s']}",
        f"- Aggregate output tokens/s: {summary['aggregate_output_tokens_per_second']}",
        "",
        "## Interpretation",
        "",
        "Use this file as endpoint-level evidence. For final ROCm evidence, only use summaries produced on the remote ROCm platform.",
    ]
    if summary.get("error_sample"):
        lines.extend(["", "## Error Sample", "", "```text", str(summary["error_sample"]), "```"])
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TP/Hybrid OpenAI-compatible vLLM endpoint.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-key", default="qwen14b")
    parser.add_argument("--model-size-label", default="14B")
    parser.add_argument("--platform", default="rocm_remote")
    parser.add_argument("--backend", default="vllm_rocm_tp")
    parser.add_argument("--mode", choices=["single_gpu", "tensor_parallel", "hybrid_tp_dp", "local_smoke"], default="tensor_parallel")
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--dp-groups", type=int, default=1)
    parser.add_argument("--gpu-list", default="0")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--num-requests", type=int, default=4)
    parser.add_argument("--prompt-type", choices=sorted(PROMPTS), default="code_generation")
    parser.add_argument("--output-dir", default="benchmark/results/model_parallel/tp_single_task")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    out = Path(args.output_dir)
    run_name = args.run_name or f"{safe_name(args.model_key)}_{safe_name(args.mode)}_tp{args.tp_size}_{safe_name(args.prompt_type)}"
    detail_path = out / f"{run_name}_detail.csv"
    summary_json = out / f"{run_name}_summary.json"
    summary_md = out / f"{run_name}_summary.md"

    prompt = PROMPTS[args.prompt_type]
    start = time.perf_counter()
    rows = asyncio.run(run_requests(args, prompt))
    wall_time_s = time.perf_counter() - start

    write_detail_csv(detail_path, rows)
    summary = build_summary(args, rows, wall_time_s, detail_path)
    write_summary(summary_json, summary_md, summary)
    print(f"Wrote {detail_path}")
    print(f"Wrote {summary_json}")
    print(f"Wrote {summary_md}")


if __name__ == "__main__":
    main()
