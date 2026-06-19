"""Code comparison tool — diff two HLS/Verilog snippets with best-practice analysis."""

import difflib
import re

from src.agent.tools.base import BaseTool, ToolResult
from src.rag.retriever import Retriever


class CodeCompareTool(BaseTool):
    name = "compare_code"
    description = (
        "对比两段HLS/Verilog代码，分析异同点和最佳实践。"
        "当用户提供两段代码并要求'对比'、'比较'、'哪个更好'、'有什么区别'时使用。"
        "输入格式：query包含两段代码，用 --- 或 === 分隔。"
        "分析维度：结构差异、pragma使用、接口设计、性能预估、最佳实践建议。"
    )

    def __init__(self, retriever: Retriever | None = None) -> None:
        self._retriever = retriever

    async def execute(self, query: str = "", **kwargs) -> ToolResult:
        code_a = kwargs.get("code_a", "")
        code_b = kwargs.get("code_b", "")

        # If query contains both codes separated by delimiters
        if not code_a and not code_b and query:
            code_a, code_b = self._split_query(query)

        if not code_a or not code_b:
            return ToolResult(
                success=False, content="",
                error="compare_code requires two code snippets. "
                      "Use compare_code(code_a='...', code_b='...') or separate with ---",
            )

        analysis = self._compare(code_a, code_b)
        return ToolResult(
            success=True,
            content=analysis,
            metadata={"len_a": len(code_a), "len_b": len(code_b)},
        )

    @staticmethod
    def _split_query(query: str) -> tuple[str, str]:
        """Split query into two code snippets."""
        for sep in ["===", "---", "\n\n\n"]:
            parts = query.split(sep, 1)
            if len(parts) == 2:
                return parts[0].strip(), parts[1].strip()
        # If no separator, try to split at common boundaries
        lines = query.strip().split("\n")
        mid = len(lines) // 2
        return "\n".join(lines[:mid]), "\n".join(lines[mid:])

    def _compare(self, code_a: str, code_b: str) -> str:
        """Generate a structured comparison of two code snippets."""
        lines = ["## 代码对比分析\n"]

        # ── 1. Diff summary ──
        lines.append("### 1. 文本差异 (Unified Diff)")
        lines.append("```diff")
        diff = difflib.unified_diff(
            code_a.splitlines(keepends=True),
            code_b.splitlines(keepends=True),
            fromfile="Code A", tofile="Code B",
            lineterm="",
        )
        diff_text = "".join(diff)
        if diff_text:
            lines.append(diff_text[:1500])
        else:
            lines.append("# 两段代码完全相同")
        lines.append("```")
        lines.append("")

        # ── 2. Structural comparison ──
        lines.append("### 2. 结构对比")
        lines.append("")

        features_a = self._extract_features(code_a)
        features_b = self._extract_features(code_b)

        rows = [
            ("维度", "Code A", "Code B"),
            (":---", ":---", ":---"),
            ("行数", str(len(code_a.splitlines())), str(len(code_b.splitlines()))),
            ("函数数", str(len(features_a["functions"])), str(len(features_b["functions"]))),
            ("循环数", str(len(features_a["loops"])), str(len(features_b["loops"]))),
            ("数组数", str(len(features_a["arrays"])), str(len(features_b["arrays"]))),
            ("Pragma数", str(len(features_a["pragmas"])), str(len(features_b["pragmas"]))),
            ("接口定义", str(len(features_a["interfaces"])), str(len(features_b["interfaces"]))),
        ]
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

        # ── 3. Pragma comparison ──
        lines.append("### 3. Pragma 使用对比")
        lines.append("")
        if features_a["pragmas"] or features_b["pragmas"]:
            pragmas_a = set(features_a["pragmas"])
            pragmas_b = set(features_b["pragmas"])
            common = pragmas_a & pragmas_b
            only_a = pragmas_a - pragmas_b
            only_b = pragmas_b - pragmas_a

            if common:
                lines.append(f"**共有**: {', '.join(sorted(common))}")
            if only_a:
                lines.append(f"**仅 Code A**: {', '.join(sorted(only_a))}")
            if only_b:
                lines.append(f"**仅 Code B**: {', '.join(sorted(only_b))}")
        else:
            lines.append("两段代码均未使用 pragma 优化指令。")
        lines.append("")

        # ── 4. Interface comparison ──
        lines.append("### 4. 接口设计对比")
        lines.append("")
        if features_a["interfaces"]:
            lines.append(f"**Code A**: {', '.join(features_a['interfaces'][:5])}")
        else:
            lines.append("**Code A**: 无显式接口 pragma")
        if features_b["interfaces"]:
            lines.append(f"**Code B**: {', '.join(features_b['interfaces'][:5])}")
        else:
            lines.append("**Code B**: 无显式接口 pragma")
        lines.append("")

        # ── 5. Recommendations ──
        lines.append("### 5. 优化建议")
        lines.append("")
        recs = self._generate_recommendations(features_a, features_b)
        for rec in recs:
            lines.append(f"- {rec}")
        lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _extract_features(code: str) -> dict:
        """Extract key features from HLS/Verilog code."""
        return {
            "functions": re.findall(
                r"(?:void|int|float|ap_[a-z]+|bool|auto)\s+(\w+)\s*\(", code
            ),
            "loops": re.findall(r"for\s*\([^)]*\)", code),
            "arrays": re.findall(r"(\w+)\s*\[[^\]]*\]", code),
            "pragmas": re.findall(r"#pragma\s+HLS\s+(\w+)", code, re.IGNORECASE),
            "interfaces": re.findall(
                r"#pragma\s+HLS\s+INTERFACE\s+.*", code, re.IGNORECASE
            ),
        }

    @staticmethod
    def _generate_recommendations(features_a: dict, features_b: dict) -> list[str]:
        """Generate optimization recommendations based on feature comparison."""
        recs = []

        # Check pragma usage
        if features_a["pragmas"] and not features_b["pragmas"]:
            recs.append("Code B 缺少 HLS pragma 优化指令，建议添加 PIPELINE/DATAFLOW 提升性能。")
        elif features_b["pragmas"] and not features_a["pragmas"]:
            recs.append("Code A 缺少 HLS pragma 优化指令，建议添加 PIPELINE/DATAFLOW 提升性能。")
        elif not features_a["pragmas"] and not features_b["pragmas"]:
            recs.append("两段代码均缺少 pragma 优化指令。建议为循环添加 PIPELINE，为顶层函数添加 DATAFLOW。")

        # Check interfaces
        if features_a["interfaces"] and not features_b["interfaces"]:
            recs.append("Code B 未定义顶层接口类型，可能导致默认接口（非最优）。建议添加 INTERFACE pragma。")
        elif features_b["interfaces"] and not features_a["interfaces"]:
            recs.append("Code A 未定义顶层接口类型，建议添加 INTERFACE pragma 指定 AXI/Memory 接口。")
        elif not features_a["interfaces"] and not features_b["interfaces"]:
            recs.append("两段代码均未显式定义顶层接口。建议根据数据传输需求添加 AXI4-Stream 或 AXI Master 接口。")

        # Check array partitioning
        has_partition_a = any("PARTITION" in p.upper() for p in features_a["pragmas"])
        has_partition_b = any("PARTITION" in p.upper() for p in features_b["pragmas"])
        if features_a["arrays"] and not has_partition_a:
            recs.append("Code A 使用了数组但未添加 ARRAY_PARTITION，可能导致内存端口冲突。")
        if features_b["arrays"] and not has_partition_b:
            recs.append("Code B 使用了数组但未添加 ARRAY_PARTITION，可能导致内存端口冲突。")

        # Check pipeline
        has_pipeline_a = any("PIPELINE" in p.upper() for p in features_a["pragmas"])
        has_pipeline_b = any("PIPELINE" in p.upper() for p in features_b["pragmas"])
        if features_a["loops"] and not has_pipeline_a:
            recs.append("Code A 包含循环但未使用 PIPELINE，可能造成较大的启动间隔 (II)。")
        if features_b["loops"] and not has_pipeline_b:
            recs.append("Code B 包含循环但未使用 PIPELINE，可能造成较大的启动间隔 (II)。")

        return recs if recs else ["两段代码的优化策略相似，建议进行 HLS 综合对比实际的延迟和资源使用。"]
