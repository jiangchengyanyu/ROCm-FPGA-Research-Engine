"""Generate ROCm vs H100 comparison reports from available evidence files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SUMMARY_GLOBS = [
    "benchmark/results/platform_compare/**/*_summary.json",
    "benchmark/results/single_card_compare/*.json",
    "benchmark/results/8gpu_parallel/*.json",
    "benchmark/results/profile/*.json",
]

TABLE_FIELDS = [
    "platform",
    "gpu_name",
    "backend",
    "model",
    "concurrency",
    "max_tokens",
    "mean_latency_s",
    "p90_latency_s",
    "aggregate_output_tokens_per_second",
    "success_rate",
    "wall_time_s",
    "source_file",
    "evidence_status",
]


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def normalize(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    try:
        source_file = str(path.relative_to(Path.cwd()))
    except ValueError:
        source_file = str(path)
    return {
        "platform": data.get("platform") or infer_platform(path),
        "gpu_name": data.get("gpu_name") or data.get("gpu") or "unknown",
        "backend": data.get("backend") or "unknown",
        "model": data.get("model") or data.get("model_name") or "unknown",
        "concurrency": data.get("concurrency") or data.get("workers") or "",
        "max_tokens": data.get("max_tokens") or "",
        "mean_latency_s": data.get("mean_latency_s") or avg_latency(data),
        "p90_latency_s": data.get("p90_latency_s"),
        "aggregate_output_tokens_per_second": data.get("aggregate_output_tokens_per_second"),
        "success_rate": data.get("success_rate") if data.get("success_rate") is not None else data.get("pass_rate"),
        "wall_time_s": data.get("wall_time_s"),
        "source_file": source_file,
        "evidence_status": data.get("evidence_status") or "available",
    }


def infer_platform(path: Path) -> str:
    text = path.as_posix().lower()
    if "h100" in text or "cuda" in text:
        return "cuda"
    if "rocm" in text or "8gpu" in text or "single_card" in text:
        return "rocm"
    return "unknown"


def avg_latency(data: dict[str, Any]) -> Any:
    averages = data.get("averages")
    if isinstance(averages, dict):
        return averages.get("latency_s")
    return None


def collect_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for pattern in SUMMARY_GLOBS:
        for path in root.glob(pattern):
            if path in seen or path.name in {"rocm_vs_h100_summary.json"}:
                continue
            if "test_unavailable" in path.as_posix():
                continue
            seen.add(path)
            data = load_json(path)
            if data is not None:
                rows.append(normalize(path, data))
    return rows


def missing_rows() -> list[dict[str, Any]]:
    return [
        {
            "platform": "rocm",
            "gpu_name": "W7900_or_remote_ROCm_GPU",
            "backend": "vllm_rocm",
            "model": "Qwen2.5-14B-Instruct",
            "concurrency": "",
            "max_tokens": "",
            "mean_latency_s": "",
            "p90_latency_s": "",
            "aggregate_output_tokens_per_second": "",
            "success_rate": "",
            "wall_time_s": "",
            "source_file": "benchmark/results/platform_compare/rocm_single_card/*_summary.json",
            "evidence_status": "missing, need rerun",
        },
        {
            "platform": "cuda",
            "gpu_name": "H100",
            "backend": "vllm_cuda",
            "model": "Qwen2.5-14B-Instruct",
            "concurrency": "",
            "max_tokens": "",
            "mean_latency_s": "",
            "p90_latency_s": "",
            "aggregate_output_tokens_per_second": "",
            "success_rate": "",
            "wall_time_s": "",
            "source_file": "benchmark/results/platform_compare/h100_baseline/*_summary.json",
            "evidence_status": "missing, need rerun",
        },
    ]


def render_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| " + " | ".join(TABLE_FIELDS) + " |",
        "|" + "|".join("---" for _ in TABLE_FIELDS) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(field, "")) for field in TABLE_FIELDS) + " |")
    return "\n".join(lines) + "\n"


def render_report(rows: list[dict[str, Any]]) -> str:
    table = render_table(rows)
    return "\n".join([
        "# ROCm vs H100 Platform Comparison Report",
        "",
        "H100 is used as a high-end CUDA reference baseline. In this project, ROCm evidence is collected on the remote website-access ROCm platform, while H100 evidence is collected from a local LAN CUDA/H100 server through an OpenAI-compatible vLLM endpoint.",
        "",
        "The ROCm competition value is not a claim that ROCm single-card latency always exceeds H100. The value is that the AMD ROCm platform completes reproducible Qwen2.5-14B serving, concurrent serving, task-level multi-GPU scaling, ROCm profiling, VRAM stress testing, and the FPGA/HLS Agent engineering loop.",
        "",
        "This report never hides failed tasks. Missing files are shown as `missing, need rerun`.",
        "",
        "## Summary Table",
        "",
        table,
        "",
        "## Interpretation Rules",
        "",
        "- Do not claim pure single-request optimized mode gives significant speedup unless reproduced evidence supports it.",
        "- Treat 8 GPU results as task-level data parallelism, not one 8-GPU chatbot.",
        "- Treat LoRA and HIP/MaxSim as prepared or smoke-test evidence unless real remote metrics prove quality/performance gains.",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ROCm and H100 platform benchmark evidence.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-dir", default="benchmark/results/platform_compare")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out = root / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows = collect_rows(root)
    if not any(row.get("platform") == "rocm" and row.get("evidence_status") != "missing, need rerun" for row in rows):
        rows.extend([missing_rows()[0]])
    if not any(row.get("platform") == "cuda" and row.get("evidence_status") != "missing, need rerun" for row in rows):
        rows.extend([missing_rows()[1]])

    payload = {"schema": "rocm_vs_h100_comparison_v1", "rows": rows}
    (out / "rocm_vs_h100_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "rocm_vs_h100_summary.md").write_text(render_report(rows), encoding="utf-8")

    table_path = root / "docs/tables/table_rocm_vs_h100.md"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text("# ROCm vs H100 Summary Table\n\n" + render_table(rows), encoding="utf-8")

    report_path = root / "docs/paper_assets/platform_comparison_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(rows), encoding="utf-8")
    print(f"Wrote {out / 'rocm_vs_h100_summary.md'}")
    print(f"Wrote {table_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
