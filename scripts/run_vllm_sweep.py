"""Remote vLLM endpoint sweep for latency/throughput evidence."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import time
from pathlib import Path
from typing import Any

import httpx


PROMPTS = [
    "Explain how ARRAY_PARTITION changes memory banking in Vitis HLS and give one code-generation checklist.",
    "Generate a verifier-friendly HLS C++ vector add top function with m_axi and s_axilite interfaces.",
    "Diagnose an HLS II=1 failure caused by memory port conflicts and propose repair strategies.",
    "Explain when DATAFLOW can improve throughput and when it may introduce stream deadlock risk.",
]


async def one_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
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
    try:
        response = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        output_tokens = usage.get("completion_tokens") or 0
        latency = time.perf_counter() - start
        return {
            "request_id": request_id,
            "ok": True,
            "latency_s": round(latency, 4),
            "prompt_tokens": usage.get("prompt_tokens", ""),
            "output_tokens": output_tokens,
            "tokens_per_second": round(output_tokens / latency, 4) if output_tokens else "",
            "error": "",
        }
    except Exception as exc:
        return {
            "request_id": request_id,
            "ok": False,
            "latency_s": round(time.perf_counter() - start, 4),
            "prompt_tokens": "",
            "output_tokens": "",
            "tokens_per_second": "",
            "error": repr(exc)[:1000],
        }


async def run_case(base_url: str, model: str, concurrency: int, max_tokens: int, timeout: int) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=timeout) as client:
        tasks = []
        for i in range(concurrency):
            prompt = PROMPTS[i % len(PROMPTS)]
            tasks.append(one_request(client, base_url, model, prompt, max_tokens, i))
        return await asyncio.gather(*tasks)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "base_url",
        "model",
        "concurrency",
        "max_tokens",
        "request_id",
        "ok",
        "latency_s",
        "prompt_tokens",
        "output_tokens",
        "tokens_per_second",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["case_id"], []).append(row)
    lines = [
        "# vLLM Endpoint Sweep Summary",
        "",
        "| Case | Concurrency | Max tokens | Success | Mean latency s | Aggregate output tokens/s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case_id, items in sorted(groups.items()):
        ok = [item for item in items if item["ok"]]
        latencies = [float(item["latency_s"]) for item in ok]
        output_tokens = sum(float(item["output_tokens"] or 0) for item in ok)
        wall = max(latencies) if latencies else 0.0
        agg_tps = output_tokens / wall if wall > 0 else 0.0
        lines.append(
            f"| {case_id} | {items[0]['concurrency']} | {items[0]['max_tokens']} | "
            f"{len(ok)}/{len(items)} | {sum(latencies)/max(len(latencies), 1):.4f} | {agg_tps:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run remote vLLM latency/throughput sweep.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen2.5-14B-Instruct")
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--max-tokens", default="256,512")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--output-csv", default="benchmark/results/single_card_compare/vllm_sweep_detail.csv")
    parser.add_argument("--output-md", default="benchmark/results/single_card_compare/vllm_sweep_summary.md")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    case_idx = 0
    for max_tokens in [int(x) for x in args.max_tokens.split(",") if x.strip()]:
        for concurrency in [int(x) for x in args.concurrency.split(",") if x.strip()]:
            case_idx += 1
            case_id = f"case_{case_idx:03d}"
            results = asyncio.run(run_case(args.base_url, args.model, concurrency, max_tokens, args.timeout))
            for item in results:
                rows.append({
                    "case_id": case_id,
                    "base_url": args.base_url,
                    "model": args.model,
                    "concurrency": concurrency,
                    "max_tokens": max_tokens,
                    **item,
                })

    write_csv(Path(args.output_csv), rows)
    write_summary(Path(args.output_md), rows)
    print(f"Wrote {args.output_csv}")
    print(f"Wrote {args.output_md}")


if __name__ == "__main__":
    main()
