"""Generate simple platform comparison figure assets.

matplotlib is optional. Without it, this script still writes Markdown tables
and missing-data notes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_rows(root: Path) -> list[dict[str, Any]]:
    path = root / "benchmark/results/platform_compare/rocm_vs_h100_summary.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("rows", [])
    except Exception:
        return []


def numeric(value: Any) -> float | None:
    try:
        if value in ("", None):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def write_figures_md(path: Path, rows: list[dict[str, Any]], generated_pngs: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Platform Figure Assets",
        "",
        "These figures are generated only from available summary JSON files. Missing evidence is explicitly marked.",
        "",
        "## Available PNGs",
        "",
    ]
    if generated_pngs:
        lines.extend(f"- `{item}`" for item in generated_pngs)
    else:
        lines.append("- none; matplotlib unavailable or insufficient data")
    lines.extend([
        "",
        "## Source Data",
        "",
        "| Platform | GPU | Concurrency | Mean latency s | Aggregate output tokens/s | Evidence status |",
        "|---|---|---:|---:|---:|---|",
    ])
    if rows:
        for row in rows:
            lines.append(
                f"| {row.get('platform')} | {row.get('gpu_name')} | {row.get('concurrency')} | "
                f"{row.get('mean_latency_s')} | {row.get('aggregate_output_tokens_per_second')} | {row.get('evidence_status')} |"
            )
    else:
        lines.append("| missing | missing |  |  |  | missing, need rerun |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def maybe_plot(root: Path, rows: list[dict[str, Any]]) -> list[str]:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return []

    out_dir = root / "benchmark/results/platform_compare/plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    available = [row for row in rows if "missing" not in str(row.get("evidence_status", ""))]
    if not available:
        return generated

    for metric, filename, ylabel in [
        ("aggregate_output_tokens_per_second", "concurrency_vs_aggregate_tps.png", "Aggregate output tokens/s"),
        ("mean_latency_s", "concurrency_vs_mean_latency.png", "Mean latency (s)"),
    ]:
        points = []
        for row in available:
            x = numeric(row.get("concurrency"))
            y = numeric(row.get(metric))
            if x is not None and y is not None:
                points.append((str(row.get("platform")), x, y))
        if not points:
            continue
        plt.figure(figsize=(7, 4))
        for platform in sorted(set(p[0] for p in points)):
            xs = [p[1] for p in points if p[0] == platform]
            ys = [p[2] for p in points if p[0] == platform]
            plt.plot(xs, ys, marker="o", label=platform)
        plt.xlabel("Concurrency")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        output = out_dir / filename
        plt.savefig(output)
        plt.close()
        generated.append(str(output))
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate platform comparison plot assets.")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    rows = load_rows(root)
    generated = maybe_plot(root, rows)
    write_figures_md(root / "docs/paper_assets/platform_figures.md", rows, generated)
    print(f"Wrote {root / 'docs/paper_assets/platform_figures.md'}")


if __name__ == "__main__":
    main()
