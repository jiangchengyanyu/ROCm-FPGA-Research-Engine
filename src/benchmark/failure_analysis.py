"""Failure analysis helpers for ROCm-FPGA benchmark runs."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"_read_error": str(exc)}


def _is_passed(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "passed"}


def _resolve_run_dir(row: dict[str, str], root: Path) -> Path | None:
    raw = (row.get("run_dir") or "").strip()
    candidates: list[Path] = []
    if raw:
        path = Path(raw)
        candidates.append(path if path.is_absolute() else root / path)
    task_id = (row.get("task_id") or "").strip()
    if task_id:
        candidates.append(root / "runs" / task_id)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else None


def _classify_failure(row: dict[str, str], verifier: dict[str, Any] | None, missing: list[str]) -> tuple[str, str]:
    error = (row.get("error") or "").strip()
    if error:
        lower = error.lower()
        if "out of memory" in lower or "oom" in lower:
            return "runtime_oom", error
        if "connection" in lower or "timeout" in lower or "api" in lower:
            return "llm_service_error", error
        return "runtime_exception", error

    if missing:
        return "missing_artifacts", ", ".join(missing)

    if verifier:
        if verifier.get("_read_error"):
            return "invalid_verifier_report", str(verifier.get("_read_error"))
        errors = verifier.get("errors") or []
        warnings = verifier.get("warnings") or []
        checks = verifier.get("checks") or []
        failed_checks = [c for c in checks if c.get("passed") is False]
        if errors:
            first = errors[0] if isinstance(errors[0], dict) else {"message": str(errors[0])}
            return "verifier_error", str(first.get("code") or first.get("message") or "verifier error")
        if failed_checks:
            return "failed_check", str(failed_checks[0].get("name") or "unknown_check")
        if warnings:
            first = warnings[0] if isinstance(warnings[0], dict) else {"message": str(warnings[0])}
            return "warning_only_failure", str(first.get("code") or first.get("message") or "warning")
        return "verifier_failed_without_detail", "verifier passed=false but no detailed issue found"

    return "csv_failed_without_artifacts", "CSV row failed but no run_dir artifacts were found"


def analyze_failures(csv_path: str | Path, output_dir: str | Path = "benchmark/results") -> dict[str, Any]:
    root = Path.cwd()
    csv_path = Path(csv_path)
    rows = _read_csv(csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    failures: list[dict[str, Any]] = []
    reason_counter: Counter[str] = Counter()
    task_type_counter: Counter[str] = Counter()

    for row in rows:
        if _is_passed(row.get("passed")):
            continue

        run_dir = _resolve_run_dir(row, root)
        missing: list[str] = []
        verifier: dict[str, Any] | None = None
        if run_dir is None or not run_dir.exists():
            missing.append("run_dir")
        else:
            for name in ["input.json", "model_output.md", "generated_code.cpp", "final_output.md", "metrics.json"]:
                if not (run_dir / name).exists():
                    missing.append(name)
            verifier_path = run_dir / "verifier_report.json"
            if verifier_path.exists():
                verifier = _read_json(verifier_path)
            else:
                missing.append("verifier_report.json")

        reason, detail = _classify_failure(row, verifier, missing)
        reason_counter[reason] += 1
        task_type_counter[row.get("task_type") or "unknown"] += 1
        failures.append({
            "task_id": row.get("task_id", ""),
            "task_type": row.get("task_type", ""),
            "reason": reason,
            "detail": detail,
            "error": row.get("error", ""),
            "repair_rounds": row.get("repair_rounds", ""),
            "run_dir": str(run_dir or ""),
            "missing_artifacts": ";".join(missing),
        })

    csv_out = output_dir / "failed_tasks.csv"
    fieldnames = [
        "task_id",
        "task_type",
        "reason",
        "detail",
        "error",
        "repair_rounds",
        "run_dir",
        "missing_artifacts",
    ]
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(failures)

    summary = {
        "input_csv": str(csv_path),
        "total_rows": len(rows),
        "failed_rows": len(failures),
        "pass_rate": (len(rows) - len(failures)) / max(len(rows), 1),
        "reason_counts": dict(reason_counter),
        "task_type_counts": dict(task_type_counter),
        "failed_tasks_csv": str(csv_out),
    }
    (output_dir / "failed_tasks_analysis.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "failed_tasks_analysis.md").write_text(
        _render_failure_markdown(summary, failures),
        encoding="utf-8",
    )
    return summary


def _render_failure_markdown(summary: dict[str, Any], failures: list[dict[str, Any]]) -> str:
    lines = [
        "# Failed Tasks Analysis",
        "",
        f"- Input CSV: `{summary['input_csv']}`",
        f"- Total rows: {summary['total_rows']}",
        f"- Failed rows: {summary['failed_rows']}",
        f"- Pass rate: {summary['pass_rate']:.2%}",
        "",
        "## Reason Counts",
        "",
        "| Reason | Count |",
        "|---|---:|",
    ]
    for reason, count in sorted(summary["reason_counts"].items()):
        lines.append(f"| {reason} | {count} |")
    if not summary["reason_counts"]:
        lines.append("| no_failed_tasks | 0 |")

    lines.extend([
        "",
        "## Failed Task Details",
        "",
        "| Task | Type | Reason | Detail | Missing artifacts |",
        "|---|---|---|---|---|",
    ])
    for item in failures:
        detail = str(item.get("detail", "")).replace("|", "\\|")[:240]
        missing = str(item.get("missing_artifacts", "")).replace("|", "\\|")
        lines.append(
            f"| {item.get('task_id', '')} | {item.get('task_type', '')} | "
            f"{item.get('reason', '')} | {detail} | {missing} |"
        )
    if not failures:
        lines.append("| no_failed_tasks | - | - | - | - |")
    lines.append("")
    return "\n".join(lines)
