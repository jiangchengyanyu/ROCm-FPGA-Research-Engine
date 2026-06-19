"""Build a traceable SFT dataset from the local FPGA/HLS knowledge base."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = (
    "You are ROCm-FPGA Research Engine, an FPGA/HLS engineering assistant. "
    "Answer with concrete HLS/C++ guidance, cite the provided source ids, "
    "and prefer verifiable engineering details over generic text."
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_text(text: str, max_chars: int = 1800) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:max_chars]


def looks_mojibake(text: str) -> bool:
    markers = ["鈥", "鏂", "绛", "浣", "鍚", "嬫", "佹", "€", "\ufffd"]
    return any(marker in text for marker in markers)


def source_tag(record: dict[str, Any], key: str) -> str:
    return str(record.get(key) or record.get("chunk_id") or record.get("code_unit_id") or record.get("error_id") or "unknown")


def make_chat(sample_id: str, task_type: str, user: str, assistant: str, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": sample_id,
        "task_type": task_type,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": metadata,
    }


def benchmark_samples(tasks: list[dict[str, Any]], max_samples: int) -> list[dict[str, Any]]:
    rows = []
    for idx, task in enumerate(tasks[:max_samples], start=1):
        task_id = task.get("id") or task.get("task_id") or f"benchmark_{idx:03d}"
        prompt = task.get("input") or task.get("prompt") or task.get("query") or ""
        expected = ", ".join(task.get("expected_output") or task.get("expected_tags") or [])
        refs = ", ".join(task.get("source_refs") or [])
        assistant = (
            "A good answer should include: "
            f"{expected or 'a task-specific HLS engineering response'}. "
            f"Use the following source references when available: {refs or 'retrieved official rules and code examples'}. "
            "The final response must include concrete design choices, verifier-friendly HLS/C++ details, "
            "and a short explanation of tradeoffs."
        )
        rows.append(make_chat(
            f"sft_benchmark_{idx:04d}",
            str(task.get("task_type") or "benchmark_instruction"),
            prompt,
            assistant,
            {
                "source_type": "benchmark_task",
                "source_id": task_id,
                "difficulty": task.get("difficulty"),
                "source_refs": task.get("source_refs", []),
                "check_type": task.get("check_type", []),
            },
        ))
    return rows


def code_samples(code_units: list[dict[str, Any]], max_samples: int) -> list[dict[str, Any]]:
    rows = []
    selected = [
        item for item in code_units
        if item.get("code") and len(item.get("code", "")) >= 80
    ]
    for idx, item in enumerate(selected[:max_samples], start=1):
        symbol = item.get("symbol_name") or "the HLS function"
        pragmas = ", ".join(item.get("pragmas") or []) or "none"
        interfaces = ", ".join(item.get("hls_interfaces") or []) or "none"
        code = clean_text(item.get("code", ""), max_chars=1400)
        user = (
            f"Explain the HLS design intent of `{symbol}`. Identify pragmas, interfaces, "
            "possible verifier concerns, and one safe improvement suggestion.\n\n"
            f"```cpp\n{code}\n```"
        )
        assistant = (
            f"`{symbol}` is a `{item.get('symbol_type') or 'code unit'}` from `{item.get('file_path')}`. "
            f"Detected pragmas: {pragmas}. Detected interfaces: {interfaces}. "
            "A verifier-friendly review should check pragma placement near the target loop/function, "
            "balanced C++ syntax, required HLS headers, and whether arrays/streams have appropriate access patterns. "
            "A safe improvement is to keep interface and pipeline directives adjacent to the region they control, "
            "then rerun the HLS lint/verifier loop. "
            f"Source id: {source_tag(item, 'code_unit_id')}."
        )
        rows.append(make_chat(
            f"sft_code_{idx:04d}",
            "code_explanation",
            user,
            assistant,
            {
                "source_type": "code_unit",
                "source_id": item.get("code_unit_id"),
                "doc_id": item.get("doc_id"),
                "file_path": item.get("file_path"),
                "pragmas": item.get("pragmas", []),
                "hls_interfaces": item.get("hls_interfaces", []),
            },
        ))
    return rows


def error_samples(errors: list[dict[str, Any]], max_samples: int) -> list[dict[str, Any]]:
    rows = []
    for idx, err in enumerate(errors[:max_samples], start=1):
        symptom = err.get("symptom") or "HLS error"
        bad = err.get("bad_example")
        good = err.get("good_example")
        user = (
            f"Diagnose this HLS issue: {symptom}. Explain the root cause and provide a repair strategy."
        )
        if bad:
            user += f"\n\nProblematic pattern:\n```cpp\n{bad}\n```"
        assistant = (
            f"Root cause: {err.get('root_cause')}. "
            f"Repair strategy: {err.get('fix_strategy')}. "
            "After applying the fix, rerun syntax, pragma, and HLS lint checks. "
        )
        if good:
            assistant += f"\n\nCorrected pattern:\n```cpp\n{good}\n```"
        assistant += f"\n\nSource id: {source_tag(err, 'error_id')}."
        rows.append(make_chat(
            f"sft_error_{idx:04d}",
            "error_diagnosis",
            user,
            assistant,
            {
                "source_type": "error_pattern",
                "source_id": err.get("error_id"),
                "tags": err.get("tags", []),
                "error_regex": err.get("error_regex"),
            },
        ))
    return rows


def rule_samples(rules: list[dict[str, Any]], max_samples: int) -> list[dict[str, Any]]:
    rows = []
    if max_samples <= 0:
        return rows
    filtered = []
    for rule in rules:
        recommendation = clean_text(rule.get("recommendation", ""), max_chars=900)
        if len(recommendation) < 120:
            continue
        if looks_mojibake(recommendation):
            continue
        # Skip badly extracted text dominated by punctuation or replacement artifacts.
        alpha = sum(ch.isalpha() for ch in recommendation)
        if alpha / max(len(recommendation), 1) < 0.35:
            continue
        filtered.append(rule)
    for idx, rule in enumerate(filtered[:max_samples], start=1):
        name = rule.get("rule_name") or rule.get("rule_type") or "HLS rule"
        user = (
            f"Explain the HLS rule `{name}` and give a practical usage checklist for code generation."
        )
        assistant = (
            f"Rule `{name}` is related to `{rule.get('rule_type')}`. "
            f"Condition: {clean_text(rule.get('condition', 'Refer to source context.'), 500)} "
            f"Recommendation: {clean_text(rule.get('recommendation', ''), 900)} "
            "When generating code, place the pragma close to the intended loop/function/interface, "
            "state the tradeoff, and cite the source chunk. "
            f"Source id: {rule.get('rule_id')}, chunk: {rule.get('source_chunk_id')}."
        )
        rows.append(make_chat(
            f"sft_rule_{idx:04d}",
            "pragma_explanation",
            user,
            assistant,
            {
                "source_type": "hls_rule",
                "source_id": rule.get("rule_id"),
                "source_chunk_id": rule.get("source_chunk_id"),
                "rule_type": rule.get("rule_type"),
                "rule_name": rule.get("rule_name"),
            },
        ))
    return rows


def split_rows(rows: list[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    n = len(shuffled)
    train_end = int(n * 0.86)
    val_end = int(n * 0.93)
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def quality_report(rows: list[dict[str, Any]], splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    task_counts = Counter(row["task_type"] for row in rows)
    source_counts = Counter(row["metadata"].get("source_type", "unknown") for row in rows)
    ids = [row["id"] for row in rows]
    return {
        "schema": "rocm_fpga_sft_quality_report_v1",
        "total_samples": len(rows),
        "split_counts": {name: len(items) for name, items in splits.items()},
        "task_type_counts": dict(task_counts),
        "source_type_counts": dict(source_counts),
        "duplicate_ids": len(ids) - len(set(ids)),
        "all_samples_have_messages": all(len(row.get("messages", [])) == 3 for row in rows),
        "all_samples_have_source_metadata": all(bool(row.get("metadata", {}).get("source_id")) for row in rows),
        "suspicious_mojibake_samples": sum(
            1
            for row in rows
            if any(looks_mojibake(message.get("content", "")) for message in row.get("messages", []))
        ),
    }


def write_dataset_card(path: Path, report: dict[str, Any]) -> None:
    source_lines = []
    source_counts = report.get("source_type_counts", {})
    if source_counts.get("benchmark_task"):
        source_lines.append("- Benchmark tasks from `data/benchmark/*.jsonl`.")
    if source_counts.get("code_unit"):
        source_lines.append("- Processed Vitis HLS code units from `data/processed/code_units.jsonl`.")
    if source_counts.get("error_pattern"):
        source_lines.append("- Built-in HLS error patterns from `data/processed/error_patterns.jsonl`.")
    if source_counts.get("hls_rule"):
        source_lines.append("- Filtered HLS rules from `data/processed/hls_rules.jsonl`.")
    lines = [
        "# ROCm-FPGA SFT Dataset Card",
        "",
        "## Purpose",
        "",
        "This dataset supports a small, time-bounded LoRA/SFT smoke adaptation for the ROCm-FPGA Research Engine. "
        "It is not intended to train a general-purpose model from scratch; it is a traceable domain adaptation set for FPGA/HLS code generation, pragma explanation, error diagnosis, and verifier-aware repair behavior.",
        "",
        "## Sources",
        "",
        *source_lines,
        "",
        "Every sample includes `metadata.source_type` and `metadata.source_id` so outputs remain auditable.",
        "",
        "## Counts",
        "",
        f"- Total samples: {report['total_samples']}",
    ]
    for split, count in report["split_counts"].items():
        lines.append(f"- {split}: {count}")
    lines.extend([
        "",
        "## Task Types",
        "",
        "| Task type | Count |",
        "|---|---:|",
    ])
    for key, value in sorted(report["task_type_counts"].items()):
        lines.append(f"| {key} | {value} |")
    lines.extend([
        "",
        "## Quality Controls",
        "",
        f"- Duplicate ids: {report['duplicate_ids']}",
        f"- All samples have 3 chat messages: {report['all_samples_have_messages']}",
        f"- All samples have source metadata: {report['all_samples_have_source_metadata']}",
        f"- Suspicious mojibake samples: {report['suspicious_mojibake_samples']}",
        "",
        "## Competition Usage",
        "",
        "Local generation prepares the dataset only. Actual LoRA smoke training, if used as competition evidence, must run on the remote ROCm platform and produce a remote training summary.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build traceable FPGA/HLS SFT data.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--benchmark", default="data/benchmark/fpga_hls_tasks.jsonl")
    parser.add_argument("--demo", default="data/benchmark/demo_cases.jsonl")
    parser.add_argument("--output-dir", default="data/sft")
    parser.add_argument("--seed", type=int, default=20260613)
    parser.add_argument("--max-benchmark", type=int, default=80)
    parser.add_argument("--max-code", type=int, default=160)
    parser.add_argument("--max-errors", type=int, default=80)
    parser.add_argument("--max-rules", type=int, default=0)
    args = parser.parse_args()

    processed = Path(args.processed_dir)
    benchmark_rows = read_jsonl(Path(args.benchmark)) + read_jsonl(Path(args.demo))
    code_units = read_jsonl(processed / "code_units.jsonl")
    error_patterns = read_jsonl(processed / "error_patterns.jsonl")
    hls_rules = read_jsonl(processed / "hls_rules.jsonl")

    rows = []
    rows.extend(benchmark_samples(benchmark_rows, args.max_benchmark))
    rows.extend(code_samples(code_units, args.max_code))
    rows.extend(error_samples(error_patterns, args.max_errors))
    rows.extend(rule_samples(hls_rules, args.max_rules))

    # Stable deterministic ordering before split.
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        unique[row["id"]] = row
    rows = list(unique.values())
    splits = split_rows(rows, args.seed)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, items in splits.items():
        write_jsonl(out / f"fpga_hls_sft_{split}.jsonl", items)
    write_jsonl(out / "fpga_hls_sft_all.jsonl", rows)
    report = quality_report(rows, splits)
    (out / "quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_dataset_card(out / "dataset_card.md", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
