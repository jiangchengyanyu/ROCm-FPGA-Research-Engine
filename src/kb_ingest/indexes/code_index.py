"""Code symbol index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_code_index(code_units: list[dict[str, Any]], output_dir: str | Path) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_symbol: dict[str, list[str]] = {}
    by_pragma: dict[str, list[str]] = {}
    by_interface: dict[str, list[str]] = {}
    for unit in code_units:
        uid = unit["code_unit_id"]
        if unit.get("symbol_name"):
            by_symbol.setdefault(unit["symbol_name"].lower(), []).append(uid)
        for pragma in unit.get("pragmas", []):
            by_pragma.setdefault(pragma.lower(), []).append(uid)
        for interface in unit.get("hls_interfaces", []):
            by_interface.setdefault(interface.lower(), []).append(uid)
    payload = {
        "by_symbol": by_symbol,
        "by_pragma": by_pragma,
        "by_interface": by_interface,
        "code_units": {u["code_unit_id"]: u for u in code_units},
    }
    (out_dir / "code_index.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload

