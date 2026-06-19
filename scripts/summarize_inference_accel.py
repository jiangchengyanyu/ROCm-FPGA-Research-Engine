"""Summarize baseline vs optimized ROCm/vLLM inference acceleration runs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


FIELDS = [
    "profile",
    "port",
    "speed_profile",
    "max_num_seqs",
    "max_num_batched_tokens",
    "kv_cache_dtype",
    "sweep_success_rate",
    "sweep_best_case",
    "sweep_best_aggregate_output_tokens_per_second",
    "sweep_mean_latency_s",
    "prefix_unique_mean_latency_s",
    "prefix_cold_mean_latency_s",
    "prefix_warm2_mean_latency_s",
    "prefix_warm3_mean_latency_s",
    "prefix_warm2_vs_cold_speedup",
    "prefix_warm3_vs_cold_speedup",
    "prefix_warm2_vs_unique_speedup",
    "evidence_status",
    "profile_dir",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def to_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def summarize_sweep(path: Path) -> dict[str, Any]:
    rows = read_csv(path)
    if not rows:
        return {
            "sweep_success_rate": "",
            "sweep_best_case": "",
            "sweep_best_aggregate_output_tokens_per_second": "",
            "sweep_mean_latency_s": "",
        }
    ok_rows = [r for r in rows if str(r.get("ok", "")).lower() == "true"]
    latencies = [x for x in (to_float(r.get("latency_s")) for r in ok_rows) if x is not None]

    by_case: dict[str, list[dict[str, str]]] = {}
    for row in ok_rows:
        by_case.setdefault(row.get("case_id", "unknown"), []).append(row)

    best_case = ""
    best_tps = 0.0
    for case_id, items in by_case.items():
        case_latencies = [x for x in (to_float(r.get("latency_s")) for r in items) if x is not None]
        output_tokens = sum(to_float(r.get("output_tokens")) or 0 for r in items)
        wall = max(case_latencies) if case_latencies else 0.0
        tps = output_tokens / wall if wall else 0.0
        if tps > best_tps:
            best_tps = tps
            best_case = case_id

    return {
        "sweep_success_rate": round(len(ok_rows) / max(len(rows), 1), 4),
        "sweep_best_case": best_case,
        "sweep_best_aggregate_output_tokens_per_second": round(best_tps, 4) if best_tps else "",
        "sweep_mean_latency_s": mean(latencies) or "",
    }


def summarize_prefix(path: Path) -> dict[str, Any]:
    data = read_json(path)
    if not isinstance(data, dict):
        return {
            "prefix_unique_mean_latency_s": "",
            "prefix_cold_mean_latency_s": "",
            "prefix_warm2_mean_latency_s": "",
            "prefix_warm3_mean_latency_s": "",
            "prefix_warm2_vs_cold_speedup": "",
            "prefix_warm3_vs_cold_speedup": "",
            "prefix_warm2_vs_unique_speedup": "",
        }
    phases = data.get("phases", {})
    speedups = data.get("speedups", {})
    return {
        "prefix_unique_mean_latency_s": phases.get("unique_prefix_control", {}).get("mean_latency_s", ""),
        "prefix_cold_mean_latency_s": phases.get("shared_round_1_cold", {}).get("mean_latency_s", ""),
        "prefix_warm2_mean_latency_s": phases.get("shared_round_2_warm", {}).get("mean_latency_s", ""),
        "prefix_warm3_mean_latency_s": phases.get("shared_round_3_warm", {}).get("mean_latency_s", ""),
        "prefix_warm2_vs_cold_speedup": speedups.get("shared_warm2_vs_shared_cold", ""),
        "prefix_warm3_vs_cold_speedup": speedups.get("shared_warm3_vs_shared_cold", ""),
        "prefix_warm2_vs_unique_speedup": speedups.get("shared_warm2_vs_unique_control", ""),
    }


def collect_profile(row_dir: Path) -> dict[str, Any]:
    meta = read_json(row_dir / "startup.json") or {}
    row = {
        "profile": row_dir.name,
        "port": meta.get("port", ""),
        "speed_profile": meta.get("speed_profile", row_dir.name),
        "max_num_seqs": meta.get("max_num_seqs", ""),
        "max_num_batched_tokens": meta.get("max_num_batched_tokens", ""),
        "kv_cache_dtype": meta.get("kv_cache_dtype", ""),
        "evidence_status": "available",
        "profile_dir": str(row_dir),
    }
    row.update(summarize_sweep(row_dir / "vllm_sweep_detail.csv"))
    row.update(summarize_prefix(row_dir / "prefix_cache" / "prefix_cache_summary.json"))
    if not (row_dir / "vllm_sweep_detail.csv").exists() and not (row_dir / "prefix_cache" / "prefix_cache_summary.json").exists():
        row["evidence_status"] = "missing, need rerun"
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})


def write_md(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# ROCm/vLLM Inference Acceleration Summary",
        "",
        "| Profile | Sweep best tok/s | Sweep mean latency s | Prefix warm2/cold | Prefix warm3/cold | Evidence |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.get('profile', '')} | {row.get('sweep_best_aggregate_output_tokens_per_second', '')} | "
            f"{row.get('sweep_mean_latency_s', '')} | {row.get('prefix_warm2_vs_cold_speedup', '')} | "
            f"{row.get('prefix_warm3_vs_cold_speedup', '')} | {row.get('evidence_status', '')} |"
        )
    lines.extend(
        [
            "",
            "## How to Read",
            "",
            "- `sweep_best_tok/s` captures general serving throughput under different concurrency/max_tokens cases.",
            "- `Prefix warm/cold` captures shared Evidence Pack reuse. Values above 1.0 indicate reduced prefill cost.",
            "- If a profile fails to start because an optimization flag is unsupported, keep the log as compatibility evidence and use the next conservative profile.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize ROCm/vLLM acceleration profile outputs.")
    parser.add_argument("--input-root", default="benchmark/results/inference_accel")
    parser.add_argument("--output-csv", default="")
    parser.add_argument("--output-md", default="")
    args = parser.parse_args()

    root = Path(args.input_root)
    rows = [collect_profile(p) for p in sorted(root.iterdir()) if p.is_dir()]
    output_csv = Path(args.output_csv) if args.output_csv else root / "inference_accel_summary.csv"
    output_md = Path(args.output_md) if args.output_md else root / "inference_accel_summary.md"
    write_csv(output_csv, rows)
    write_md(output_md, rows)
    (root / "inference_accel_summary.json").write_text(
        json.dumps({"schema": "inference_accel_summary_v1", "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {output_csv}")
    print(f"Wrote {output_md}")


if __name__ == "__main__":
    main()
