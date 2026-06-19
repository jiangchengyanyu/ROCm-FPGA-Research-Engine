"""Optional compile checker wrapper."""

from __future__ import annotations

from src.agent.tools.code_verifier import CodeVerifier
from src.verifier.base import CheckResult


class CompileChecker:
    def check(self, text: str) -> CheckResult:
        report = CodeVerifier(enable_compile=True).verify(text)
        attempted = report.compile_attempted
        passed = report.compile_passed is not False
        return CheckResult(
            name="compile",
            passed=passed,
            message="compile check skipped" if not attempted else f"compile_passed={report.compile_passed}",
            metadata=report.to_dict(),
        )

