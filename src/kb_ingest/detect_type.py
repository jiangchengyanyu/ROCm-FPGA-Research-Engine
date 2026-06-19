"""Document type detection for local knowledge ingestion."""

from __future__ import annotations

from pathlib import Path


CODE_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh", ".tcl", ".py"}


def detect_doc_type(path: str | Path, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    p = Path(path)
    suffix = p.suffix.lower()
    normalized = str(p).replace("\\", "/").lower()
    name = p.name.lower()
    if "error" in normalized and suffix in {".json", ".jsonl", ".yaml", ".yml", ".md", ".txt"}:
        return "error_pattern"
    if "rocm" in normalized or "vllm" in normalized or "profile" in normalized:
        return "rocm_doc"
    if suffix in CODE_EXTS:
        return "code"
    if suffix == ".pdf":
        if "/docs/" in normalized or name.startswith("ug") or "vitis" in name:
            return "manual"
        return "paper"
    if suffix in {".md", ".txt"}:
        return "markdown"
    return "markdown"


def language_from_path(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    return {
        ".c": "c",
        ".cc": "cpp",
        ".cpp": "cpp",
        ".cxx": "cpp",
        ".h": "cpp",
        ".hpp": "cpp",
        ".tcl": "tcl",
        ".py": "python",
        ".v": "verilog",
        ".sv": "systemverilog",
    }.get(suffix, "text")

