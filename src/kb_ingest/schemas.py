"""Pydantic schemas for processed FPGA/HLS knowledge assets."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha1
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


DocType = Literal["manual", "paper", "code", "error_pattern", "rocm_doc", "markdown"]
EvidenceLevel = Literal["official_rule", "official_example", "paper_claim", "code_example", "error_pattern", "general"]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_id(prefix: str, *parts: Any, length: int = 16) -> str:
    text = "::".join(str(p) for p in parts if p is not None)
    return f"{prefix}_{sha1(text.encode('utf-8')).hexdigest()[:length]}"


def file_sha1(path: str | Path) -> str:
    h = sha1()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class SerializableModel(BaseModel):
    def to_dict(self) -> dict[str, Any]:
        return self.dict()


class DocumentRecord(SerializableModel):
    doc_id: str
    source_path: str
    doc_type: DocType
    title: str = ""
    source_name: str
    version: str | None = None
    year: int | None = None
    authors: list[str] = Field(default_factory=list)
    official: bool = False
    license: str | None = None
    hash: str
    created_at: str = Field(default_factory=now_iso)


class ChunkRecord(SerializableModel):
    chunk_id: str
    doc_id: str
    doc_type: str
    text: str
    heading_path: list[str] = Field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None
    section_id: str | None = None
    token_count: int = 0
    evidence_level: EvidenceLevel = "general"
    entities: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    parent_chunk_id: str | None = None
    source_locator: dict[str, Any] = Field(default_factory=dict)


class CodeUnitRecord(SerializableModel):
    code_unit_id: str
    doc_id: str
    file_path: str
    language: str
    symbol_name: str | None = None
    symbol_type: Literal["function", "class", "kernel", "pragma_region", "file", "snippet"] = "file"
    signature: str | None = None
    code: str
    surrounding_context: str = ""
    includes: list[str] = Field(default_factory=list)
    pragmas: list[str] = Field(default_factory=list)
    hls_interfaces: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class HLSRuleRecord(SerializableModel):
    rule_id: str
    source_chunk_id: str
    rule_type: Literal["pragma", "interface", "pipeline", "dataflow", "memory", "stream", "loop", "type", "compile"]
    rule_name: str
    condition: str = ""
    recommendation: str
    anti_patterns: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
    evidence_level: Literal["official_rule", "official_example"] = "official_rule"


class PaperCardRecord(SerializableModel):
    paper_id: str
    title: str
    year: int | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    task: list[str] = Field(default_factory=list)
    method_keywords: list[str] = Field(default_factory=list)
    hardware_keywords: list[str] = Field(default_factory=list)
    model_keywords: list[str] = Field(default_factory=list)
    contribution_summary: str = ""
    limitation_summary: str = ""
    relevant_chunks: list[str] = Field(default_factory=list)


class ErrorPatternRecord(SerializableModel):
    error_id: str
    symptom: str
    error_regex: str | None = None
    root_cause: str
    fix_strategy: str
    bad_example: str | None = None
    good_example: str | None = None
    related_rules: list[str] = Field(default_factory=list)
    related_chunks: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class IngestedCorpus(SerializableModel):
    documents: list[DocumentRecord] = Field(default_factory=list)
    chunks: list[ChunkRecord] = Field(default_factory=list)
    code_units: list[CodeUnitRecord] = Field(default_factory=list)
    hls_rules: list[HLSRuleRecord] = Field(default_factory=list)
    paper_cards: list[PaperCardRecord] = Field(default_factory=list)
    error_patterns: list[ErrorPatternRecord] = Field(default_factory=list)

