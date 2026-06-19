"""Manifest and JSONL persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from src.kb_ingest.schemas import SerializableModel, now_iso


def write_jsonl(path: str | Path, records: Iterable[SerializableModel | dict[str, Any]]) -> int:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as f:
        for record in records:
            payload = record.to_dict() if hasattr(record, "to_dict") else record
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return rows
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_manifest(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"created_at": now_iso(), **payload}
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
