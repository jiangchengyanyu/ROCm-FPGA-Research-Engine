"""Structured evidence passed from retrieval to generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvidenceItem:
    content: str
    source: str
    evidence_type: str
    title: str = ""
    page: int | None = None
    file_path: str | None = None
    chunk_id: str | None = None
    evidence_level: str = "supporting"
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidencePack:
    query: str
    task_type: str
    official_rules: list[EvidenceItem] = field(default_factory=list)
    code_examples: list[EvidenceItem] = field(default_factory=list)
    paper_methods: list[EvidenceItem] = field(default_factory=list)
    error_patterns: list[EvidenceItem] = field(default_factory=list)
    rocm_notes: list[EvidenceItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "task_type": self.task_type,
            "official_rules": [x.to_dict() for x in self.official_rules],
            "code_examples": [x.to_dict() for x in self.code_examples],
            "paper_methods": [x.to_dict() for x in self.paper_methods],
            "error_patterns": [x.to_dict() for x in self.error_patterns],
            "rocm_notes": [x.to_dict() for x in self.rocm_notes],
        }

    def counts(self) -> dict[str, int]:
        return {
            "num_official_rules": len(self.official_rules),
            "num_code_examples": len(self.code_examples),
            "num_paper_methods": len(self.paper_methods),
            "num_error_patterns": len(self.error_patterns),
            "num_rocm_notes": len(self.rocm_notes),
        }

    def as_prompt_context(self, max_items: int = 8) -> str:
        sections: list[str] = []
        groups = [
            ("官方规则", self.official_rules),
            ("代码示例", self.code_examples),
            ("论文方法", self.paper_methods),
            ("错误模式", self.error_patterns),
            ("ROCm平台说明", self.rocm_notes),
        ]
        used = 0
        for title, items in groups:
            if not items:
                continue
            sections.append(f"### {title}")
            for item in items:
                if used >= max_items:
                    break
                source = item.source or item.file_path or "unknown"
                sections.append(f"- source={source}; chunk={item.chunk_id}; evidence={item.content}")
                used += 1
        return "\n".join(sections) if sections else "暂无可用证据。"

