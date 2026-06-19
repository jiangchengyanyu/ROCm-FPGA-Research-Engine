"""Code verification wrapper for generated HLS snippets."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from src.agent.tools.base import BaseTool, ToolResult
from src.agent.tools.hls_lint import HLSLinter, extract_cpp_code


@dataclass
class VerificationReport:
    passed: bool
    lint: dict[str, Any]
    compile_attempted: bool
    compile_passed: bool | None
    compile_stdout: str = ""
    compile_stderr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CodeVerifier:
    """Runs local lint and optional host compiler syntax check."""

    def __init__(self, enable_compile: bool = True) -> None:
        self.enable_compile = enable_compile

    def verify(self, text: str) -> VerificationReport:
        code = extract_cpp_code(text)
        lint_report = HLSLinter().lint(code)
        compile_attempted = False
        compile_passed: bool | None = None
        compile_stdout = ""
        compile_stderr = ""

        compiler = shutil.which("g++") or shutil.which("clang++")
        if self.enable_compile and compiler and not self._uses_vendor_headers(code):
            compile_attempted = True
            compile_passed, compile_stdout, compile_stderr = self._compile_syntax(compiler, code)

        passed = lint_report.passed and (compile_passed is not False)
        return VerificationReport(
            passed=passed,
            lint=lint_report.to_dict(),
            compile_attempted=compile_attempted,
            compile_passed=compile_passed,
            compile_stdout=compile_stdout,
            compile_stderr=compile_stderr,
        )

    @staticmethod
    def _uses_vendor_headers(code: str) -> bool:
        vendor_headers = ("hls_stream.h", "ap_int.h", "ap_fixed.h", "ap_axi_sdata.h")
        return any(header in code for header in vendor_headers)

    @staticmethod
    def _compile_syntax(compiler: str, code: str) -> tuple[bool, str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            cpp = Path(tmp) / "candidate.cpp"
            obj = Path(tmp) / "candidate.o"
            cpp.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [compiler, "-std=c++17", "-fsyntax-only", str(cpp), "-o", str(obj)],
                capture_output=True,
                text=True,
                timeout=20,
            )
            return proc.returncode == 0, proc.stdout[-2000:], proc.stderr[-4000:]


class CodeVerifierTool(BaseTool):
    name = "verify_hls_code"
    description = "Verify generated HLS/C++ code with local lint and optional syntax check."

    async def execute(self, **kwargs: Any) -> ToolResult:
        code = kwargs.get("code", "")
        enable_compile = bool(kwargs.get("enable_compile", True))
        report = CodeVerifier(enable_compile=enable_compile).verify(code)
        return ToolResult(
            success=report.passed,
            content=self._format(report),
            metadata=report.to_dict(),
        )

    @staticmethod
    def _format(report: VerificationReport) -> str:
        lines = [f"verification_passed={report.passed}"]
        lint_issues = report.lint.get("issues", [])
        if lint_issues:
            lines.append("lint_issues:")
            for issue in lint_issues:
                lines.append(f"- [{issue['severity']}] {issue['code']}: {issue['message']}")
        else:
            lines.append("lint_issues: none")
        if report.compile_attempted:
            lines.append(f"compile_passed={report.compile_passed}")
            if report.compile_stderr:
                lines.append(report.compile_stderr)
        else:
            lines.append("compile_attempted=false")
        return "\n".join(lines)
