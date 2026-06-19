"""Lightweight C/C++ structural checks."""

from __future__ import annotations

from src.agent.tools.hls_lint import extract_cpp_code
from src.verifier.base import CheckResult


class CPPSyntaxChecker:
    def check(self, text: str) -> CheckResult:
        code = extract_cpp_code(text)
        passed = code.count("{") == code.count("}") and code.count("(") == code.count(")")
        message = "basic bracket structure passed" if passed else "unbalanced braces or parentheses"
        return CheckResult(
            name="cpp_syntax",
            passed=passed,
            message=message,
            metadata={"code_chars": len(code)},
        )

