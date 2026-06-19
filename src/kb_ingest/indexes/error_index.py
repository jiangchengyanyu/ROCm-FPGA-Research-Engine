"""Error-pattern index."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def build_error_index(error_patterns: list[dict[str, Any]], output_dir: str | Path) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"patterns": error_patterns}
    (out_dir / "error_index.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def match_errors(index: dict[str, Any], text: str) -> list[dict[str, Any]]:
    matches = []
    for pattern in index.get("patterns", []):
        regex = pattern.get("error_regex")
        if regex and re.search(regex, text, flags=re.IGNORECASE):
            matches.append(pattern)
        elif pattern.get("symptom", "").lower() in text.lower():
            matches.append(pattern)
    return matches

