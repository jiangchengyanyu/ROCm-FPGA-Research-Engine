"""Generate the final ROCm run summary from collected evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TABLES = [
    "table_model_serving.md",
    "table_single_card_concurrency.md",
    "table_8gpu_scaling.md",
    "table_agent_benchmark.md",
    "table_rocm_evidence.md",
    "table_failure_analysis.md",
]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--inventory", default="benchmark/results/rocm_result_inventory.json")
    parser.add_argument("--tables-dir", default="docs/tables")
    parser.add_argument("--output", default="benchmark/results/FINAL_ROCM_RUN_SUMMARY.md")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    inventory_path = root / args.inventory
    inventory = json.loads(inventory_path.read_text(encoding="utf-8")) if inventory_path.exists() else {}
    out = root / args.output
    out.parent.mkdir(parents=True, exist_ok=True)

    missing = inventory.get("missing", [])
    lines = [
        "# FINAL ROCm Run Summary",
        "",
        "## Evidence Status",
        "",
        "This report is generated from reproduced files when available. Historical observations are listed separately and are not treated as final evidence unless corresponding files exist.",
        "",
        f"- Missing evidence items: {len(missing)}",
    ]
    if missing:
        lines.append("- Need rerun:")
        lines.extend(f"  - {item}" for item in missing)
    else:
        lines.append("- All expected evidence files are available.")

    lines.extend([
        "",
        "## Competition Positioning",
        "",
        "ROCm-FPGA Research Engine is an FPGA/HLS engineering-loop system rather than a plain RAG chatbot. It combines processed FPGA/HLS knowledge, Evidence Pack retrieval, 14B ROCm/vLLM generation, static HLS verification, repair loops, benchmark artifacts, and ROCm performance evidence.",
        "",
        "## Tables",
        "",
    ])

    tables_dir = root / args.tables_dir
    for table in TABLES:
        content = read(tables_dir / table)
        if content:
            lines.append(content)
            lines.append("")
        else:
            lines.append(f"## {table}")
            lines.append("")
            lines.append("missing, need rerun")
            lines.append("")

    lines.extend([
        "## Previous Observed Results",
        "",
        "The following JSON block records previous observations only. Use it as a rerun target, not as final evidence.",
        "",
        "```json",
        json.dumps(inventory.get("previous_observed_results", {}), ensure_ascii=False, indent=2),
        "```",
        "",
        "## Next Rerun Commands",
        "",
        "```bash",
        "python -m src.runtime.rocm_env",
        "bash deployment/run_demo.sh",
        "bash deployment/run_benchmark.sh",
        "bash deployment/run_profile.sh",
        "python scripts/collect_rocm_results.py",
        "python scripts/make_paper_tables.py",
        "python scripts/generate_final_report.py",
        "```",
    ])

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
