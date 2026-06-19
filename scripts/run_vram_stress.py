"""Remote VRAM stress sweep through an existing vLLM endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx


def amd_smi_snapshot() -> dict[str, Any]:
    exe = shutil.which("amd-smi")
    if not exe:
        return {"available": False, "stdout": "", "stderr": "amd-smi not found"}
    try:
        proc = subprocess.run([exe, "metric"], capture_output=True, text=True, timeout=30)
        return {
            "available": True,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-12000:],
            "stderr": proc.stderr[-4000:],
        }
    except Exception as exc:
        return {"available": True, "error": repr(exc)}


def make_prompt(target_words: int) -> str:
    seed = (
        "FPGA HLS design requires balancing memory banking, pipeline initiation interval, "
        "stream depth, interface pragmas, and verifier-friendly C++ structure. "
    )
    words = []
    seed_words = seed.split()
    while len(words) < target_words:
        words.extend(seed_words)
    body = " ".join(words[:target_words])
    return (
        "Analyze the following long FPGA/HLS design context and summarize the key implementation risks, "
        "then give a compact repair checklist.\n\n" + body
    )


async def one_request(client: httpx.AsyncClient, base_url: str, model: str, prompt_words: int, max_tokens: int, idx: int) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        response = await client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": make_prompt(prompt_words)}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            },
        )
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        return {
            "request_id": idx,
            "ok": True,
            "latency_s": round(time.perf_counter() - start, 4),
            "prompt_tokens": usage.get("prompt_tokens", ""),
            "output_tokens": usage.get("completion_tokens", ""),
            "error": "",
        }
    except Exception as exc:
        return {
            "request_id": idx,
            "ok": False,
            "latency_s": round(time.perf_counter() - start, 4),
            "prompt_tokens": "",
            "output_tokens": "",
            "error": repr(exc)[:1000],
        }


async def run_case(base_url: str, model: str, concurrency: int, prompt_words: int, max_tokens: int, timeout: int) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=timeout) as client:
        tasks = [one_request(client, base_url, model, prompt_words, max_tokens, idx) for idx in range(concurrency)]
        return await asyncio.gather(*tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run remote vLLM VRAM stress sweep.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen2.5-14B-Instruct")
    parser.add_argument("--concurrency", default="1,2,4")
    parser.add_argument("--prompt-words", default="512,2048,4096")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output-dir", default="benchmark/results/vram_stress")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    detail = []
    case_idx = 0
    for words in [int(x) for x in args.prompt_words.split(",") if x.strip()]:
        for conc in [int(x) for x in args.concurrency.split(",") if x.strip()]:
            case_idx += 1
            case_id = f"stress_{case_idx:03d}"
            before = amd_smi_snapshot()
            start = time.perf_counter()
            results = asyncio.run(run_case(args.base_url, args.model, conc, words, args.max_tokens, args.timeout))
            elapsed = time.perf_counter() - start
            after = amd_smi_snapshot()
            detail.append({
                "case_id": case_id,
                "concurrency": conc,
                "prompt_words": words,
                "max_tokens": args.max_tokens,
                "elapsed_s": round(elapsed, 4),
                "success": sum(1 for item in results if item["ok"]),
                "total": len(results),
                "results": results,
                "amd_smi_before": before,
                "amd_smi_after": after,
            })

    (out / "vram_stress_detail.json").write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# VRAM Stress Summary",
        "",
        "| Case | Concurrency | Prompt words | Max tokens | Success | Elapsed s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in detail:
        lines.append(
            f"| {item['case_id']} | {item['concurrency']} | {item['prompt_words']} | "
            f"{item['max_tokens']} | {item['success']}/{item['total']} | {item['elapsed_s']} |"
        )
    lines.extend([
        "",
        "This stress test must be run on the remote ROCm platform. Local outputs are not competition evidence.",
        "",
    ])
    (out / "vram_stress_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out / 'vram_stress_summary.md'}")


if __name__ == "__main__":
    main()
