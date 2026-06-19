"""Benchmark vLLM prefix-cache/prefill behavior with shared FPGA evidence packs.

The benchmark is endpoint-only and platform-neutral. On ROCm it is intended to
show the effect of --enable-prefix-caching and chunked-prefill configurations.
It preserves failures as structured evidence instead of crashing.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import httpx


CSV_FIELDS = [
    "phase",
    "round_id",
    "request_id",
    "base_url",
    "model",
    "prefix_mode",
    "prefix_chars",
    "prefix_tokens_est",
    "max_tokens",
    "ok",
    "latency_s",
    "prompt_tokens",
    "output_tokens",
    "tokens_per_second",
    "error",
]


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def build_shared_prefix(repeat: int) -> str:
    atoms = [
        "[UG1399 PIPELINE] Place PIPELINE on loops after checking loop-carried dependencies.",
        "[UG1399 ARRAY_PARTITION] Partition local arrays to increase available memory ports.",
        "[UG1399 DATAFLOW] Use DATAFLOW across producer/consumer stages and check stream depth.",
        "[Vitis HLS INTERFACE] Use m_axi for array memory and s_axilite for scalar control.",
        "[Verifier] Generated code must include top-level function, valid pragmas, and required headers.",
        "[Repair] If II=1 fails, inspect memory ports, dependencies, and missing array partition variables.",
    ]
    return "\n".join(atoms * repeat)


def build_unique_prefix(seed: int, repeat: int) -> str:
    base = build_shared_prefix(repeat)
    return base + f"\n[Unique evidence marker] request={seed}; no prefix reuse expected.\n"


def build_suffix(request_id: int) -> str:
    tasks = [
        "Generate a Vitis HLS vector-add kernel with m_axi and s_axilite interfaces, then explain pragmas.",
        "Diagnose an II=1 failure caused by memory port conflicts and propose verifier-friendly repairs.",
        "Explain DATAFLOW risks in a streaming FFT-style HLS pipeline and give a safe code skeleton.",
        "Design a 2D convolution HLS kernel using line buffers and state which loops should be pipelined.",
        "Compare ARRAY_PARTITION and ARRAY_RESHAPE for local buffers in matrix multiplication.",
        "Write a checklist for making generated HLS code pass pragma legality checks.",
    ]
    return tasks[request_id % len(tasks)]


async def one_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    phase: str,
    round_id: int,
    request_id: int,
    prefix_mode: str,
    prefix_chars: int,
    prefix_tokens_est: int,
    max_tokens: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    try:
        response = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        output_tokens = usage.get("completion_tokens") or 0
        latency = time.perf_counter() - start
        return {
            "phase": phase,
            "round_id": round_id,
            "request_id": request_id,
            "base_url": base_url,
            "model": model,
            "prefix_mode": prefix_mode,
            "prefix_chars": prefix_chars,
            "prefix_tokens_est": prefix_tokens_est,
            "max_tokens": max_tokens,
            "ok": True,
            "latency_s": round(latency, 4),
            "prompt_tokens": usage.get("prompt_tokens", estimate_tokens(prompt)),
            "output_tokens": output_tokens,
            "tokens_per_second": round(output_tokens / latency, 4) if output_tokens else "",
            "error": "",
        }
    except Exception as exc:
        return {
            "phase": phase,
            "round_id": round_id,
            "request_id": request_id,
            "base_url": base_url,
            "model": model,
            "prefix_mode": prefix_mode,
            "prefix_chars": prefix_chars,
            "prefix_tokens_est": prefix_tokens_est,
            "max_tokens": max_tokens,
            "ok": False,
            "latency_s": round(time.perf_counter() - start, 4),
            "prompt_tokens": "",
            "output_tokens": "",
            "tokens_per_second": "",
            "error": repr(exc)[:1000],
        }


async def run_phase(
    base_url: str,
    model: str,
    phase: str,
    round_id: int,
    requests: int,
    prefix_repeat: int,
    max_tokens: int,
    timeout: int,
    unique_prefix: bool,
) -> list[dict[str, Any]]:
    limits = httpx.Limits(max_connections=1, max_keepalive_connections=1)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        rows = []
        for request_id in range(requests):
            if unique_prefix:
                prefix = build_unique_prefix(round_id * 1000 + request_id, prefix_repeat)
                prefix_mode = "unique"
            else:
                prefix = build_shared_prefix(prefix_repeat)
                prefix_mode = "shared"
            prompt = prefix + "\n\nTask:\n" + build_suffix(request_id)
            rows.append(
                await one_request(
                    client,
                    base_url,
                    model,
                    prompt,
                    phase,
                    round_id,
                    request_id,
                    prefix_mode,
                    len(prefix),
                    estimate_tokens(prefix),
                    max_tokens,
                )
            )
        return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    phase_items: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        phase_items.setdefault(str(row["phase"]), []).append(row)

    phases: dict[str, Any] = {}
    for phase, items in phase_items.items():
        ok = [item for item in items if item.get("ok") is True]
        latencies = [float(item["latency_s"]) for item in ok]
        output_tokens = sum(float(item.get("output_tokens") or 0) for item in ok)
        wall_estimate = sum(latencies)
        phases[phase] = {
            "requests": len(items),
            "success": len(ok),
            "success_rate": len(ok) / max(len(items), 1),
            "mean_latency_s": round(statistics.mean(latencies), 4) if latencies else None,
            "p50_latency_s": round(statistics.median(latencies), 4) if latencies else None,
            "total_latency_s": round(wall_estimate, 4),
            "aggregate_output_tokens_per_second": round(output_tokens / wall_estimate, 4) if wall_estimate else None,
            "error_sample": next((item.get("error", "") for item in items if item.get("error")), ""),
        }

    def ratio(a: str, b: str) -> float | None:
        left = phases.get(a, {}).get("mean_latency_s")
        right = phases.get(b, {}).get("mean_latency_s")
        if left and right:
            return round(float(left) / float(right), 4)
        return None

    return {
        "schema": "prefix_cache_benchmark_summary_v1",
        "phases": phases,
        "speedups": {
            "shared_warm2_vs_shared_cold": ratio("shared_round_1_cold", "shared_round_2_warm"),
            "shared_warm3_vs_shared_cold": ratio("shared_round_1_cold", "shared_round_3_warm"),
            "shared_warm2_vs_unique_control": ratio("unique_prefix_control", "shared_round_2_warm"),
            "shared_warm3_vs_unique_control": ratio("unique_prefix_control", "shared_round_3_warm"),
        },
    }


def write_summary_md(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Prefix Cache / Prefill Benchmark Summary",
        "",
        "| Phase | Requests | Success | Mean latency s | Total latency s | Aggregate output tok/s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for phase, item in summary["phases"].items():
        lines.append(
            f"| {phase} | {item['requests']} | {item['success']}/{item['requests']} | "
            f"{item['mean_latency_s']} | {item['total_latency_s']} | {item['aggregate_output_tokens_per_second']} |"
        )
    lines.extend(["", "## Speedup Ratios", ""])
    for key, value in summary["speedups"].items():
        lines.append(f"- {key}: {value if value is not None else 'N/A'}x")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "The benchmark uses a repeated FPGA/HLS Evidence Pack prefix and different task suffixes.",
        "When vLLM prefix caching is enabled, later shared-prefix rounds should reduce prefill cost.",
        "Use the warm-vs-cold speedup as optimization evidence only when all compared phases have success_rate=1.0.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark shared-prefix prefill/cache behavior.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8028/v1")
    parser.add_argument("--model", default="Qwen2.5-14B-Instruct")
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--prefix-repeat", type=int, default=80)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output-dir", default="benchmark/results/inference_accel/prefix_cache")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    phases = [
        ("unique_prefix_control", 0, True),
        ("shared_round_1_cold", 1, False),
        ("shared_round_2_warm", 2, False),
        ("shared_round_3_warm", 3, False),
    ]
    for phase, round_id, unique in phases:
        rows.extend(
            asyncio.run(
                run_phase(
                    args.base_url,
                    args.model,
                    phase,
                    round_id,
                    args.requests,
                    args.prefix_repeat,
                    args.max_tokens,
                    args.timeout,
                    unique,
                )
            )
        )

    out = Path(args.output_dir)
    detail_path = out / "prefix_cache_detail.csv"
    summary_json = out / "prefix_cache_summary.json"
    summary_md = out / "prefix_cache_summary.md"
    write_csv(detail_path, rows)
    summary = summarize(rows)
    summary.update(
        {
            "base_url": args.base_url,
            "model": args.model,
            "requests_per_phase": args.requests,
            "prefix_repeat": args.prefix_repeat,
            "max_tokens": args.max_tokens,
            "detail_csv": str(detail_path),
        }
    )
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary_md(summary_md, summary)
    print(f"Wrote {detail_path}")
    print(f"Wrote {summary_json}")
    print(f"Wrote {summary_md}")


if __name__ == "__main__":
    main()
