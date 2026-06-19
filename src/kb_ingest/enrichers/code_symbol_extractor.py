"""Regex-based HLS/C++ symbol extraction."""

from __future__ import annotations

import re
from pathlib import Path

from src.kb_ingest.detect_type import language_from_path
from src.kb_ingest.enrichers.metadata_enricher import extract_tags
from src.kb_ingest.schemas import CodeUnitRecord, stable_id


INCLUDE_RE = re.compile(r"#\s*include\s*[<\"]([^>\"]+)[>\"]")
PRAGMA_RE = re.compile(r"#\s*pragma\s+HLS\s+([A-Za-z_][A-Za-z0-9_]*)(.*)")
FUNC_RE = re.compile(
    r"((?:inline\s+|static\s+|extern\s+)?(?:void|int|float|double|bool|ap_[u]?int\s*<[^>]+>|[\w:<>]+)\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*\((?P<args>[^;{}]*)\)\s*\{)",
    re.MULTILINE,
)


def extract_includes(code: str) -> list[str]:
    return sorted(set(INCLUDE_RE.findall(code)))


def extract_pragmas(code: str) -> list[str]:
    return sorted(set(m.group(1).upper() for m in PRAGMA_RE.finditer(code)))


def extract_interfaces(code: str) -> list[str]:
    vals = set()
    for match in PRAGMA_RE.finditer(code):
        line = match.group(0)
        for token in ["m_axi", "s_axilite", "axis", "ap_memory", "ap_ctrl_none"]:
            if token in line:
                vals.add(token)
    return sorted(vals)


def _find_matching_brace(code: str, open_pos: int) -> int:
    depth = 0
    for idx in range(open_pos, len(code)):
        ch = code[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx + 1
    return len(code)


def extract_code_units(code: str, file_path: str, doc_id: str) -> list[CodeUnitRecord]:
    language = language_from_path(file_path)
    includes = extract_includes(code)
    units: list[CodeUnitRecord] = []
    matches = list(FUNC_RE.finditer(code))
    if not matches:
        units.append(CodeUnitRecord(
            code_unit_id=stable_id("code", doc_id, file_path, "file"),
            doc_id=doc_id,
            file_path=file_path,
            language=language,
            symbol_name=Path(file_path).stem,
            symbol_type="file",
            signature=None,
            code=code,
            includes=includes,
            pragmas=extract_pragmas(code),
            hls_interfaces=extract_interfaces(code),
            tags=extract_tags(code),
        ))
        return units

    for match in matches:
        start = match.start()
        brace_pos = code.find("{", match.start())
        end = _find_matching_brace(code, brace_pos)
        snippet = code[start:end].strip()
        signature = match.group(1).strip().rstrip("{").strip()
        name = match.group("name")
        units.append(CodeUnitRecord(
            code_unit_id=stable_id("code", doc_id, file_path, name, signature),
            doc_id=doc_id,
            file_path=file_path,
            language=language,
            symbol_name=name,
            symbol_type="kernel" if "#pragma HLS" in snippet else "function",
            signature=signature,
            code=snippet,
            surrounding_context=code[max(0, start - 500): min(len(code), end + 500)],
            includes=includes,
            pragmas=extract_pragmas(snippet),
            hls_interfaces=extract_interfaces(snippet),
            tags=extract_tags(snippet),
        ))
    return units

