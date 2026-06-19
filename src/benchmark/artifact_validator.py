"""Validate run artifacts produced by end-to-end benchmark runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


REQUIRED_FILES = [
    "input.json",
    "evidence_pack.json",
    "model_output.md",
    "generated_code.cpp",
    "initial_verifier_report.json",
    "final_output.md",
    "verifier_report.json",
    "repair_history.json",
    "run_manifest.json",
    "metrics.json",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_json(path: Path) -> tuple[dict[str, Any] | None, str]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), ""
    except Exception as exc:
        return None, str(exc)


def _resolve_run_dir(row: dict[str, str], root: Path) -> Path:
    raw = (row.get("run_dir") or "").strip()
    if raw:
        path = Path(raw)
        return path if path.is_absolute() else root / path
    task_id = row.get("task_id") or ""
    return root / "runs" / task_id


def _is_nonempty_file(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 0


def validate_artifacts(csv_path: str | Path, output_dir: str | Path = "benchmark/results") -> dict[str, Any]:
    root = Path.cwd()
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_csv(csv_path)

    details: list[dict[str, Any]] = []
    ok_count = 0

    for row in rows:
        task_id = row.get("task_id", "")
        run_dir = _resolve_run_dir(row, root)
        missing: list[str] = []
        empty: list[str] = []
        invalid_json: list[str] = []
        warnings: list[str] = []

        if not run_dir.exists():
            missing.append("run_dir")
        else:
            for name in REQUIRED_FILES:
                path = run_dir / name
                if not path.exists():
                    missing.append(name)
                elif not _is_nonempty_file(path):
                    empty.append(name)

            for name in [
                "input.json",
                "evidence_pack.json",
                "initial_verifier_report.json",
                "verifier_report.json",
                "repair_history.json",
                "run_manifest.json",
                "metrics.json",
            ]:
                path = run_dir / name
                if path.exists() and path.stat().st_size > 0:
                    payload, error = _load_json(path)
                    if error:
                        invalid_json.append(f"{name}: {error}")
                    elif name == "verifier_report.json":
                        if "passed" not in (payload or {}):
                            warnings.append("verifier_report.json missing passed field")
                    elif name == "metrics.json":
                        metrics = payload or {}
                        for field in ["latency_s", "retrieval_latency_s", "generation_latency_s"]:
                            if field not in metrics:
                                warnings.append(f"metrics.json missing {field}")
                    elif name == "run_manifest.json":
                        manifest = payload or {}
                        if manifest.get("schema") != "rocm_fpga_agent_run_v1":
                            warnings.append("run_manifest.json has unexpected schema")
                        if manifest.get("task_id") and task_id and manifest.get("task_id") != task_id:
                            warnings.append("run_manifest.json task_id mismatch")
                    elif name == "evidence_pack.json":
                        evidence = payload or {}
                        for field in ["official_rules", "code_examples", "paper_methods", "error_patterns"]:
                            if field not in evidence:
                                warnings.append(f"evidence_pack.json missing {field}")

        valid = not missing and not empty and not invalid_json
        if valid:
            ok_count += 1
        details.append({
            "task_id": task_id,
            "passed": row.get("passed", ""),
            "run_dir": str(run_dir),
            "artifact_valid": valid,
            "missing": ";".join(missing),
            "empty": ";".join(empty),
            "invalid_json": ";".join(invalid_json),
            "warnings": ";".join(warnings),
        })

    csv_out = output_dir / "artifact_integrity_report.csv"
    fieldnames = [
        "task_id",
        "passed",
        "run_dir",
        "artifact_valid",
        "missing",
        "empty",
        "invalid_json",
        "warnings",
    ]
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(details)

    summary = {
        "input_csv": str(csv_path),
        "total_rows": len(rows),
        "valid_artifact_rows": ok_count,
        "artifact_valid_rate": ok_count / max(len(rows), 1),
        "invalid_rows": len(rows) - ok_count,
        "required_files": REQUIRED_FILES,
        "detail_csv": str(csv_out),
    }
    (output_dir / "artifact_integrity_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "artifact_integrity_report.md").write_text(
        _render_markdown(summary, details),
        encoding="utf-8",
    )
    return summary


def _render_markdown(summary: dict[str, Any], details: list[dict[str, Any]]) -> str:
    lines = [
        "# Artifact Integrity Report",
        "",
        f"- Input CSV: `{summary['input_csv']}`",
        f"- Total rows: {summary['total_rows']}",
        f"- Valid artifact rows: {summary['valid_artifact_rows']}",
        f"- Artifact valid rate: {summary['artifact_valid_rate']:.2%}",
        f"- Invalid rows: {summary['invalid_rows']}",
        "",
        "## Required Files",
        "",
    ]
    lines.extend(f"- `{name}`" for name in summary["required_files"])
    lines.extend([
        "",
        "## Invalid Or Warning Rows",
        "",
        "| Task | Valid | Missing | Empty | Invalid JSON | Warnings |",
        "|---|---|---|---|---|---|",
    ])
    emitted = 0
    for item in details:
        if item["artifact_valid"] and not item["warnings"]:
            continue
        emitted += 1
        lines.append(
            f"| {item['task_id']} | {item['artifact_valid']} | "
            f"{item['missing'] or '-'} | {item['empty'] or '-'} | "
            f"{item['invalid_json'] or '-'} | {item['warnings'] or '-'} |"
        )
    if emitted == 0:
        lines.append("| all_rows | True | - | - | - | - |")
    lines.append("")
    return "\n".join(lines)
