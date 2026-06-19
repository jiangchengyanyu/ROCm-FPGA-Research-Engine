"""Error-pattern loader with built-in HLS repair cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from src.kb_ingest.schemas import ErrorPatternRecord, stable_id


BUILTIN_ERROR_PATTERNS = [
    {
        "symptom": "Cannot achieve II=1",
        "error_regex": r"cannot achieve.*II\s*=\s*1|unable to schedule.*II",
        "root_cause": "Loop-carried dependency, memory port conflict, or resource sharing prevents the requested initiation interval.",
        "fix_strategy": "Check dependencies, partition arrays, increase memory ports, or relax II before forcing PIPELINE II=1.",
        "tags": ["pipeline", "ii", "dependency", "memory"],
    },
    {
        "symptom": "memory port limitation",
        "error_regex": r"limited memory ports|port conflict|unable to schedule load",
        "root_cause": "Multiple accesses compete for the same BRAM/array port in one cycle.",
        "fix_strategy": "Use ARRAY_PARTITION/ARRAY_RESHAPE, separate buffers, or restructure access pattern.",
        "tags": ["memory", "array_partition", "bram"],
    },
    {
        "symptom": "invalid pragma location",
        "error_regex": r"pragma.*ignored|invalid pragma|not applied",
        "root_cause": "The pragma is placed outside the function/loop/array declaration region it targets.",
        "fix_strategy": "Move PIPELINE/UNROLL near the loop and ARRAY_PARTITION near the target array declaration.",
        "tags": ["pragma", "pipeline", "unroll"],
    },
    {
        "symptom": "missing HLS header",
        "error_regex": r"hls::stream|ap_uint|ap_int|ap_fixed.*not.*declared|unknown type",
        "root_cause": "HLS-specific type is used without the corresponding header.",
        "fix_strategy": "Include <hls_stream.h> for hls::stream, <ap_int.h> for ap_uint/ap_int, and <ap_fixed.h> for ap_fixed.",
        "tags": ["header", "hls_stream", "ap_int"],
    },
    {
        "symptom": "stream deadlock",
        "error_regex": r"deadlock|blocking read|blocking write",
        "root_cause": "Producer/consumer rates or DATAFLOW channels are unbalanced.",
        "fix_strategy": "Check read/write counts, add FIFO depth, and ensure producer and consumer execute under DATAFLOW.",
        "tags": ["stream", "dataflow", "deadlock"],
    },
    {
        "symptom": "dataflow ignored",
        "error_regex": r"DATAFLOW.*ignored|dataflow.*not applied",
        "root_cause": "The region does not contain separable tasks or has dependencies preventing concurrent execution.",
        "fix_strategy": "Split computation into functions/loops connected by streams or arrays with clear producer-consumer boundaries.",
        "tags": ["dataflow", "task_level_parallelism"],
    },
    {
        "symptom": "interface pragma missing",
        "error_regex": r"missing.*interface|no interface specified",
        "root_cause": "Top function arguments do not define expected AXI/control protocols.",
        "fix_strategy": "Add m_axi for memory arrays, axis for streams, and s_axilite for scalar/control arguments.",
        "tags": ["interface", "m_axi", "axis", "s_axilite"],
    },
    {
        "symptom": "m_axi burst not inferred",
        "error_regex": r"burst.*not inferred|failed.*burst",
        "root_cause": "Memory access is non-contiguous or loop structure hides sequential accesses.",
        "fix_strategy": "Use contiguous access, simple affine loops, local buffering, and aligned memory transactions.",
        "tags": ["m_axi", "burst", "memory"],
    },
]


def _record_from_dict(data: dict[str, Any], source: str) -> ErrorPatternRecord:
    symptom = str(data.get("symptom") or data.get("title") or "unknown error")
    return ErrorPatternRecord(
        error_id=str(data.get("error_id") or stable_id("err", source, symptom)),
        symptom=symptom,
        error_regex=data.get("error_regex"),
        root_cause=str(data.get("root_cause") or ""),
        fix_strategy=str(data.get("fix_strategy") or data.get("fix") or ""),
        bad_example=data.get("bad_example"),
        good_example=data.get("good_example"),
        related_rules=list(data.get("related_rules") or []),
        related_chunks=list(data.get("related_chunks") or []),
        tags=list(data.get("tags") or []),
    )


def load_error_patterns(path: str | Path | None = None) -> list[ErrorPatternRecord]:
    if path is None:
        return [_record_from_dict(item, "builtin") for item in BUILTIN_ERROR_PATTERNS]
    p = Path(path)
    if not p.exists():
        return []
    if p.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or []
    elif p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
    elif p.suffix.lower() == ".jsonl":
        data = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        data = [{"symptom": p.stem, "root_cause": "", "fix_strategy": p.read_text(encoding="utf-8", errors="replace")}]
    if isinstance(data, dict):
        data = data.get("patterns", [data])
    return [_record_from_dict(item, str(p)) for item in data]
