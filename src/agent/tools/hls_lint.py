"""Lightweight HLS C/C++ lint checks for local pre-ROCm preparation.

This is intentionally conservative. It does not replace Vitis HLS synthesis;
it catches common structural issues before sending generated code to ROCm.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import re
from typing import Any

from src.agent.tools.base import BaseTool, ToolResult


@dataclass
class LintIssue:
    severity: str
    code: str
    message: str
    hint: str = ""


@dataclass
class HLSLintReport:
    passed: bool
    issues: list[LintIssue]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "issues": [asdict(issue) for issue in self.issues],
            "metrics": self.metrics,
        }


CPP_BLOCK_RE = re.compile(r"```(?:cpp|c\+\+|c|cc|h|hpp)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
FUNC_RE = re.compile(
    r"(?P<ret>\b(?:void|int|float|double|ap_[u]?int\s*<[^>]+>|ap_[u]?fixed\s*<[^>]+>)\b[\w\s:<>,*&]*)"
    r"\s+(?P<name>[A-Za-z_]\w*)\s*\((?P<args>[^;{}]*)\)\s*\{",
    re.MULTILINE,
)
PRAGMA_RE = re.compile(r"#\s*pragma\s+HLS\s+([A-Za-z_][A-Za-z0-9_]*)\b(.*)")
LOOP_RE = re.compile(r"\b(for|while)\s*\(")


def extract_cpp_code(text: str) -> str:
    """Extract the first fenced C/C++ block, otherwise return raw text."""
    match = CPP_BLOCK_RE.search(text)
    return match.group(1).strip() if match else text.strip()


class HLSLinter:
    """Rule-based HLS code checker."""

    VALID_PRAGMAS = {
        "PIPELINE",
        "UNROLL",
        "ARRAY_PARTITION",
        "ARRAY_RESHAPE",
        "DATAFLOW",
        "INTERFACE",
        "INLINE",
        "RESOURCE",
        "BIND_STORAGE",
        "BIND_OP",
        "LOOP_TRIPCOUNT",
        "DEPENDENCE",
        "STREAM",
        "ALLOCATION",
    }

    HLS_TYPES = ("hls::stream", "ap_uint", "ap_int", "ap_fixed", "ap_ufixed")

    def lint(self, text: str) -> HLSLintReport:
        code = extract_cpp_code(text)
        issues: list[LintIssue] = []

        stripped = self._strip_comments(code)
        funcs = list(FUNC_RE.finditer(stripped))
        pragmas = list(PRAGMA_RE.finditer(stripped))
        loops = list(LOOP_RE.finditer(stripped))

        self._check_code_present(code, issues)
        self._check_balanced_braces(stripped, issues)
        self._check_top_function(funcs, issues)
        self._check_hls_headers(stripped, issues)
        self._check_pragmas(stripped, pragmas, issues)
        self._check_pragmas_near_targets(stripped, pragmas, issues)
        self._check_stream_usage(stripped, issues)
        self._check_array_partition(stripped, pragmas, issues)

        metrics = {
            "code_chars": len(code),
            "function_count": len(funcs),
            "pragma_count": len(pragmas),
            "loop_count": len(loops),
            "uses_hls_stream": "hls::stream" in stripped,
            "uses_ap_types": any(t in stripped for t in ("ap_uint", "ap_int", "ap_fixed", "ap_ufixed")),
        }
        passed = not any(issue.severity == "error" for issue in issues)
        return HLSLintReport(passed=passed, issues=issues, metrics=metrics)

    @staticmethod
    def _strip_comments(code: str) -> str:
        code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
        code = re.sub(r"//.*", "", code)
        return code

    @staticmethod
    def _line_of(text: str, pos: int) -> int:
        return text.count("\n", 0, pos) + 1

    def _check_code_present(self, code: str, issues: list[LintIssue]) -> None:
        if len(code.strip()) < 40:
            issues.append(LintIssue("error", "EMPTY_OR_TOO_SHORT", "代码过短，无法作为 HLS 顶层实现检查。"))

    def _check_balanced_braces(self, code: str, issues: list[LintIssue]) -> None:
        if code.count("{") != code.count("}"):
            issues.append(LintIssue("error", "UNBALANCED_BRACES", "花括号数量不匹配。", "检查函数体和循环体是否闭合。"))
        if code.count("(") != code.count(")"):
            issues.append(LintIssue("error", "UNBALANCED_PARENS", "圆括号数量不匹配。"))

    def _check_top_function(self, funcs: list[re.Match[str]], issues: list[LintIssue]) -> None:
        if not funcs:
            issues.append(LintIssue("error", "NO_TOP_FUNCTION", "未识别到 C/C++ 顶层函数。", "输出应包含类似 `void top(...) { ... }` 的函数。"))
            return
        names = [m.group("name") for m in funcs]
        if "main" in names and len(names) == 1:
            issues.append(LintIssue("warning", "MAIN_ONLY", "只发现 main 函数，HLS 通常需要明确顶层函数。"))

    def _check_hls_headers(self, code: str, issues: list[LintIssue]) -> None:
        if "hls::stream" in code and "#include <hls_stream.h>" not in code and '#include "hls_stream.h"' not in code:
            issues.append(LintIssue("error", "MISSING_HLS_STREAM_HEADER", "使用 hls::stream 但缺少 hls_stream.h。"))
        if any(t in code for t in ("ap_uint", "ap_int")) and "#include <ap_int.h>" not in code and '#include "ap_int.h"' not in code:
            issues.append(LintIssue("error", "MISSING_AP_INT_HEADER", "使用 ap_int/ap_uint 但缺少 ap_int.h。"))
        if any(t in code for t in ("ap_fixed", "ap_ufixed")) and "#include <ap_fixed.h>" not in code and '#include "ap_fixed.h"' not in code:
            issues.append(LintIssue("error", "MISSING_AP_FIXED_HEADER", "使用 ap_fixed/ap_ufixed 但缺少 ap_fixed.h。"))

    def _check_pragmas(self, code: str, pragmas: list[re.Match[str]], issues: list[LintIssue]) -> None:
        for match in pragmas:
            pragma = match.group(1).upper()
            if pragma not in self.VALID_PRAGMAS:
                line = self._line_of(code, match.start())
                issues.append(LintIssue("warning", "UNKNOWN_PRAGMA", f"第 {line} 行 pragma `{pragma}` 不在本地白名单中。"))
            if pragma == "ARRAY_PARTITION" and "variable=" not in match.group(2):
                issues.append(LintIssue("error", "ARRAY_PARTITION_NO_VARIABLE", "ARRAY_PARTITION 缺少 variable= 参数。"))
            if pragma == "INTERFACE" and not any(mode in match.group(2) for mode in ("m_axi", "s_axilite", "axis", "ap_ctrl_none", "ap_memory")):
                issues.append(LintIssue("warning", "INTERFACE_NO_MODE", "INTERFACE pragma 未识别到常见接口模式。"))

    def _check_pragmas_near_targets(self, code: str, pragmas: list[re.Match[str]], issues: list[LintIssue]) -> None:
        lines = code.splitlines()
        for match in pragmas:
            pragma = match.group(1).upper()
            line_idx = self._line_of(code, match.start()) - 1
            window = "\n".join(lines[line_idx + 1: line_idx + 4])
            if pragma in {"PIPELINE", "UNROLL"} and not LOOP_RE.search(window):
                issues.append(LintIssue(
                    "warning",
                    f"{pragma}_NOT_NEAR_LOOP",
                    f"{pragma} pragma 后 3 行内未发现循环，可能放置位置不合理。",
                ))
            if pragma == "DATAFLOW":
                body_after = "\n".join(lines[line_idx + 1: line_idx + 20])
                if body_after.count("(") < 3 and "hls::stream" not in code:
                    issues.append(LintIssue("warning", "DATAFLOW_WEAK_REGION", "DATAFLOW 区域内未明显发现多个任务或 stream。"))

    def _check_stream_usage(self, code: str, issues: list[LintIssue]) -> None:
        if "hls::stream" in code and re.search(r"hls::stream\s*<[^>]+>\s+\w+\s*\[", code):
            issues.append(LintIssue("warning", "STREAM_ARRAY", "检测到 hls::stream 数组，确认是否需要 ARRAY_OF_STREAMS 设计。"))
        if re.search(r"\w+\s*\[\s*\d+\s*\]\s*=", code):
            issues.append(LintIssue("warning", "ARRAY_INIT", "检测到数组初始化，确认综合资源和初始化方式是否符合预期。"))

    def _check_array_partition(self, code: str, pragmas: list[re.Match[str]], issues: list[LintIssue]) -> None:
        for match in pragmas:
            pragma = match.group(1).upper()
            args = match.group(2)
            if pragma != "ARRAY_PARTITION":
                continue
            var_match = re.search(r"variable\s*=\s*([A-Za-z_]\w*)", args)
            if var_match and var_match.group(1) not in code:
                issues.append(LintIssue("warning", "ARRAY_PARTITION_UNKNOWN_VAR", f"ARRAY_PARTITION 指向变量 `{var_match.group(1)}`，但代码中未明显找到该变量。"))


class HLSLintTool(BaseTool):
    name = "hls_lint"
    description = "Rule-based HLS C/C++ lint checker for generated code."

    async def execute(self, **kwargs: Any) -> ToolResult:
        code = kwargs.get("code", "")
        report = HLSLinter().lint(code)
        return ToolResult(
            success=report.passed,
            content=self._format(report),
            metadata=report.to_dict(),
        )

    @staticmethod
    def _format(report: HLSLintReport) -> str:
        if not report.issues:
            return "HLS lint passed with no issues."
        lines = ["HLS lint issues:"]
        for issue in report.issues:
            lines.append(f"- [{issue.severity}] {issue.code}: {issue.message}")
            if issue.hint:
                lines.append(f"  hint: {issue.hint}")
        return "\n".join(lines)
