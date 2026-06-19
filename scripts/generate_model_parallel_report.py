"""Generate the paper-facing model-parallel report from available artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_text(path: Path, fallback: str) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else fallback


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="docs/paper_assets/model_parallel_report.md")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    comparison = load_json(root / "benchmark/results/model_parallel/tp_dp_comparison_summary.json")
    index = load_json(root / "benchmark/results/model_parallel/model_parallel_result_index.json")

    tp_table = read_text(root / "docs/tables/table_tp_vs_dp.md", "_missing, need rerun_")
    feasibility_table = read_text(root / "docs/tables/table_model_parallel_feasibility.md", "_missing, need rerun_")
    hybrid_table = read_text(root / "docs/tables/table_hybrid_tp_dp.md", "_missing, need rerun_")

    summaries = index.get("summaries", [])
    remote_summary_count = sum(
        1
        for item in summaries
        if item.get("mode") != "local_smoke" and item.get("status") != "endpoint_unavailable"
    )
    local_validation_count = sum(1 for item in summaries if item.get("mode") == "local_smoke")
    dp_status = comparison.get("data_parallel_summary", {}).get("status", "available")
    lines = [
        "# Model Parallel ROCm Evidence Report",
        "",
        "## Role in the Competition Story",
        "",
        "This enhancement separates two different multi-GPU capabilities. Data parallelism shards FPGA/HLS benchmark tasks across multiple vLLM services and proves batch throughput. Tensor parallelism starts one vLLM service with multiple visible AMD GPUs and proves that one request can consume multiple GPUs. Hybrid TPxDP combines both: each request uses multiple GPUs, while multiple endpoint groups process benchmark shards in parallel.",
        "",
        "The report intentionally preserves missing, OOM, and endpoint-unavailable states. These states should be rerun or explained on the remote ROCm platform instead of being hidden.",
        "",
        "## Current Evidence Status",
        "",
        f"- Remote candidate endpoint summary count: {remote_summary_count}",
        f"- Local validation summary count: {local_validation_count}",
        f"- DP evidence status: {dp_status}",
        "- Local endpoint-unavailable smoke files are validation artifacts only, not final ROCm evidence.",
        "",
        "## TP vs DP",
        "",
        tp_table,
        "",
        "## Model Feasibility",
        "",
        feasibility_table,
        "",
        "## Hybrid TPxDP",
        "",
        hybrid_table,
        "",
        "## Remote Run Recommendation",
        "",
        "1. Run `bash deployment/preflight_remote.sh` and keep the generated environment report.",
        "2. Run `bash deployment/run_tp_single_task.sh` for a quick TP8 smoke on 14B.",
        "3. Run `bash deployment/run_tp_matrix.sh` for 14B TP2/TP4/TP8 evidence.",
        "4. Set `LARGE_MODEL_PATH` and `LARGE_MODEL_NAME`, then run `bash deployment/run_model_parallel_suite.sh`.",
        "5. Run `python scripts/collect_model_parallel_results.py`, `python scripts/compare_tp_dp.py`, and `python scripts/generate_model_parallel_report.py` after each remote round.",
    ]

    out = root / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
