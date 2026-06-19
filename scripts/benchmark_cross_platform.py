"""Unified cross-platform vLLM endpoint benchmark.

This script is intentionally platform-neutral. It can be run on ROCm, CUDA/H100,
or locally against an unavailable endpoint. Missing endpoints produce structured
`endpoint_unavailable` evidence rather than crashing.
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
        "You are given a long FPGA/HLS design review context. Discuss memory banking, ARRAY_PARTITION, "
        "DATAFLOW, stream depth, interface pragmas, and repair strategies for II=1 failures. "
        + "FPGA HLS evidence pack context. " * 180
    ),
    "shared_prefix_evidence_pack": (
        "Evidence Pack: [UG1399 PIPELINE] place pipeline directives near loops. "
        "[UG1399 ARRAY_PARTITION] partition local arrays to increase memory ports. "
        "[Vitis examples] use m_axi for arrays and s_axilite for scalar control. "
        "Task: generate a concise verifier-friendly answer for an HLS matrix multiplication optimization."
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
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "unknown"


def estimate_tokens(text: str) -> int:
    # Conservative estimate for mixed English/code prompts.
    return max(1, math.ceil(len(text) / 4))


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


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
        output_tokens = usage.get("completion_tokens")
        if output_tokens is None:
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            output_tokens = estimate_tokens(content)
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
            "error": repr(exc)[:1000],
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
    output_tokens = sum(float(row.get("output_tokens_est") or 0) for row in successes)
    endpoint_unavailable = bool(rows) and not successes
    token_method = "api_usage_or_estimated"
    if successes and all(row.get("output_tokens_est") for row in successes):
        token_method = "api_usage_when_available_estimated_fallback"
    return {
        "schema": "platform_compare_summary_v1",
        "platform": args.platform,
        "gpu_name": args.gpu_name,
        "backend": args.backend,
        "model": args.model,
        "dtype": args.dtype,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "num_requests": args.num_requests,
        "prompt_type": args.prompt_type,
        "wall_time_s": round(wall_time_s, 4),
        "mean_latency_s": round(statistics.mean(latencies), 4) if latencies else None,
        "p50_latency_s": percentile(latencies, 0.50),
        "p90_latency_s": percentile(latencies, 0.90),
        "p99_latency_s": percentile(latencies, 0.99),
        "aggregate_output_tokens_per_second": round(output_tokens / wall_time_s, 4) if wall_time_s > 0 else None,
        "success_rate": len(successes) / max(len(rows), 1),
        "failed_count": len(failures),
        "token_count_method": token_method,
        "evidence_status": "endpoint_unavailable" if endpoint_unavailable else "available",
        "detail_csv": str(detail_path),
        "error_sample": failures[0].get("error", "") if failures else "",
    }


def write_summary(path_json: Path, path_md: Path, summary: dict[str, Any]) -> None:
    path_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Platform Benchmark Summary",
        "",
        f"- Evidence status: {summary['evidence_status']}",
        f"- Platform: {summary['platform']}",
        f"- GPU: {summary['gpu_name']}",
        f"- Backend: {summary['backend']}",
        f"- Model: {summary['model']}",
        f"- Prompt type: {summary['prompt_type']}",
        f"- Concurrency: {summary['concurrency']}",
        f"- Max tokens: {summary['max_tokens']}",
        f"- Requests: {summary['num_requests']}",
        f"- Success rate: {summary['success_rate']:.2%}",
        f"- Mean latency: {summary['mean_latency_s']}",
        f"- P90 latency: {summary['p90_latency_s']}",
        f"- Aggregate output tokens/s: {summary['aggregate_output_tokens_per_second']}",
        f"- Token count method: {summary['token_count_method']}",
        "",
        "## Notes",
        "",
        "H100 is a CUDA high-end reference baseline. ROCm competition value is reproducible serving, concurrency, multi-GPU task-level scaling, profiling, VRAM stress, and the complete FPGA/HLS Agent loop.",
    ]
    if summary.get("error_sample"):
        lines.extend(["", "## Error Sample", "", "```text", str(summary["error_sample"]), "```"])
    path_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible vLLM endpoint with a unified schema.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--gpu-name", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--num-requests", type=int, default=8)
    parser.add_argument("--prompt-type", choices=sorted(PROMPTS), default="short_hls")
    parser.add_argument("--output-dir", default="benchmark/results/platform_compare")
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()

    prompt = PROMPTS[args.prompt_type]
    out = Path(args.output_dir)
    stem = f"{safe_name(args.platform)}_{safe_name(args.gpu_name)}_{safe_name(args.prompt_type)}"
    detail_path = out / f"{stem}_detail.csv"
    summary_json = out / f"{stem}_summary.json"
    summary_md = out / f"{stem}_summary.md"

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
