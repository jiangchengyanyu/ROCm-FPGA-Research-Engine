"""Remote benchmark for ColBERT-style MaxSim reranking."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rocm_ops.maxsim import benchmark_torch


def parse_ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "backend",
        "batch_docs",
        "query_tokens",
        "doc_tokens",
        "dim",
        "dtype",
        "device",
        "elapsed_ms",
        "pairs_per_second",
        "tokens_compared",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_markdown(path: Path, rows: list[dict[str, Any]], detail_json: str) -> None:
    lines = [
        "# MaxSim Rerank Benchmark",
        "",
        "This benchmark measures a ColBERT-style MaxSim scoring primitive used for token-level reranking.",
        "It is intended to run on the remote ROCm platform. Local results are not competition evidence.",
        "",
        f"- Detail JSON: `{detail_json}`",
        "",
        "| Backend | Device | Batch docs | Query tokens | Doc tokens | Dim | DType | Mean ms | Pairs/s |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['backend']} | {row['device']} | {row['batch_docs']} | {row['query_tokens']} | "
            f"{row['doc_tokens']} | {row['dim']} | {row['dtype']} | {row['elapsed_ms']} | {row['pairs_per_second']} |"
        )
    lines.extend([
        "",
        "## Why This Matters",
        "",
        "The main agent retrieves candidate FPGA/HLS evidence with a hybrid lexical/structured retriever. "
        "A token-level MaxSim reranker is a natural next optimization target because it improves fine-grained matching "
        "for long technical queries while creating a concrete ROCm operator benchmark.",
        "",
        "## Evidence Boundary",
        "",
        "Only results generated on the remote ROCm platform should be used in the final paper/PPT.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MaxSim rerank benchmark.")
    parser.add_argument("--batch-docs", default="32,128,512")
    parser.add_argument("--query-tokens", default="16,32")
    parser.add_argument("--doc-tokens", default="128,256")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--output-dir", default="benchmark/results/maxsim")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for batch_docs in parse_ints(args.batch_docs):
        for query_tokens in parse_ints(args.query_tokens):
            for doc_tokens in parse_ints(args.doc_tokens):
                result, timings = benchmark_torch(
                    batch_docs=batch_docs,
                    query_tokens=query_tokens,
                    doc_tokens=doc_tokens,
                    dim=args.dim,
                    dtype=args.dtype,
                    device=args.device,
                    warmup=args.warmup,
                    iters=args.iters,
                )
                row = result.to_dict()
                rows.append(row)
                details.append({"summary": row, "timings_ms": [round(x, 4) for x in timings]})

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "maxsim_benchmark.csv"
    detail_path = out / "maxsim_benchmark_detail.json"
    md_path = out / "maxsim_summary.md"
    write_csv(csv_path, rows)
    detail_path.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(md_path, rows, str(detail_path))
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
