"""Unified HLS rule checker wrapping the existing local linter."""

from __future__ import annotations

from src.agent.tools.code_verifier import CodeVerifier
from src.verifier.base import VerifierReport


class HLSRuleChecker:
    def __init__(self, enable_compile: bool = False) -> None:
        self.enable_compile = enable_compile

    def verify(self, text: str) -> VerifierReport:
        legacy = CodeVerifier(enable_compile=self.enable_compile).verify(text)
        errors: list[dict] = []
        warnings: list[dict] = []
        for issue in legacy.lint.get("issues", []):
            record = {
                "code": issue.get("code"),
                "message": issue.get("message"),
                "hint": issue.get("hint", ""),
                "source": "hls_lint",
            }
            if issue.get("severity") == "error":
                errors.append(record)
            else:
                warnings.append(record)

        if legacy.compile_passed is False:
            errors.append({
                "code": "HOST_COMPILE_FAILED",
                "message": legacy.compile_stderr[-2000:],
                "source": "compile_checker",
            })

        repair_hint = None
        if errors or warnings:
            parts = [f"{x.get('code')}: {x.get('message')}" for x in errors + warnings]
            repair_hint = "\n".join(parts)

        return VerifierReport(
            passed=legacy.passed,
            errors=errors,
            warnings=warnings,
            checks=[
                {"name": "hls_lint", "passed": legacy.lint.get("passed", False), "metadata": legacy.lint.get("metrics", {})},
                {"name": "compile", "attempted": legacy.compile_attempted, "passed": legacy.compile_passed},
            ],
            repair_hint=repair_hint,
            raw=legacy.to_dict(),
        )

