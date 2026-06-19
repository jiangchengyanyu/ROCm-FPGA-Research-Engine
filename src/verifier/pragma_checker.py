"""Pragma-focused checks."""

from __future__ import annotations

import re

from src.verifier.base import CheckResult


PRAGMA_RE = re.compile(r"#\s*pragma\s+HLS\s+([A-Za-z_][A-Za-z0-9_]*)\b")


class PragmaChecker:
    def check(self, text: str) -> CheckResult:
        pragmas = [m.group(1).upper() for m in PRAGMA_RE.finditer(text)]
        passed = bool(pragmas)
        return CheckResult(
            name="pragma",
            passed=passed,
            message="HLS pragmas detected" if passed else "no HLS pragma detected",
            metadata={"pragmas": pragmas, "pragma_count": len(pragmas)},
        )

