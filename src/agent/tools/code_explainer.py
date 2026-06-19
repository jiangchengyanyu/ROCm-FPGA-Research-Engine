"""Code explainer tool — line-by-line HLS/Verilog explanation with pragma cross-reference."""

import re

from src.agent.tools.base import BaseTool, ToolResult
from src.rag.retriever import Retriever


class CodeExplainerTool(BaseTool):
    name = "explain_code"
    description = (
        "逐行解释HLS/Verilog代码。当用户粘贴代码并询问'这段代码做了什么'、"
        "'解释这个pragma'、'这个写法是什么意思'、'帮我分析这段HLS'时使用。"
        "输入可以是完整的HLS函数、pragma块或Verilog模块。"
        "涵盖：pragma解析、数据流分析、接口解读、性能特征识别。"
    )

    def __init__(self, retriever: Retriever | None = None) -> None:
        self._retriever = retriever

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(collection_name="fpga_docs")
        return self._retriever

    async def execute(self, query: str = "", **kwargs) -> ToolResult:
        """Analyze HLS/Verilog code and explain each pragma and structural element.

        The query should contain the code snippet to explain.
        """
        code = query.strip()
        if not code:
            return ToolResult(
                success=False, content="",
                error="explain_code requires code text as input. Paste the HLS/Verilog code to explain.",
            )

        # Detect language
        language = self._detect_language(code)

        # Extract pragmas
        pragmas = self._extract_pragmas(code)

        # Search docs for each pragma
        pragma_docs: dict[str, str] = {}
        for pragma in pragmas:
            try:
                results = self.retriever.search(
                    f"HLS pragma {pragma}", top_k=2,
                )
                if results:
                    pragma_docs[pragma] = results[0].text[:200]
                else:
                    pragma_docs[pragma] = ""
            except Exception:
                pragma_docs[pragma] = ""

        # Extract structural elements
        structure = self._extract_structure(code, language)

        # Build analysis output
        lines = self._build_analysis(code, pragmas, pragma_docs, structure, language)
        return ToolResult(
            success=True,
            content="\n".join(lines),
            metadata={
                "pragmas": list(pragmas),
                "language": language,
                "has_interfaces": bool(structure.get("interfaces")),
                "has_loops": bool(structure.get("loops")),
            },
        )

    @staticmethod
    def _detect_language(code: str) -> str:
        if re.search(r"#pragma\s+HLS", code, re.IGNORECASE):
            return "hls"
        if re.search(r"\b(module|always|assign|reg|wire)\b", code):
            return "verilog"
        if re.search(r"\b(VITIS_LOOP|hls::|ap_int|ap_fixed)\b", code):
            return "hls"
        return "unknown"

    @staticmethod
    def _extract_pragmas(code: str) -> list[str]:
        """Extract HLS pragma directives from code."""
        pragmas = []
        for match in re.finditer(r"#pragma\s+HLS\s+(\w+)", code, re.IGNORECASE):
            name = match.group(1).upper()
            if name not in pragmas:
                pragmas.append(name)
        return sorted(pragmas)

    @staticmethod
    def _extract_structure(code: str, language: str) -> dict:
        """Extract structural elements from the code."""
        structure: dict[str, list[str]] = {
            "functions": [],
            "loops": [],
            "interfaces": [],
            "arrays": [],
        }

        # Functions
        for m in re.finditer(
            r"(?:void|int|float|ap_int\S*|ap_fixed\S*|hls::stream\S*)\s+(\w+)\s*\(",
            code,
        ):
            structure["functions"].append(m.group(1))

        # Loops
        for m in re.finditer(r"(for|while)\s*\([^)]+\)", code):
            structure["loops"].append(m.group(0)[:60])

        # Interfaces
        if re.search(r"#pragma\s+HLS\s+INTERFACE", code, re.IGNORECASE):
            for m in re.finditer(r"#pragma\s+HLS\s+INTERFACE\s+\w+\s+\w+\s*=\s*(\w+)", code, re.IGNORECASE):
                structure["interfaces"].append(m.group(1))

        # Arrays
        for m in re.finditer(r"(\w+)\s*\[[^\]]+\](?:\s*\[[^\]]+\])*\s*;", code):
            structure["arrays"].append(m.group(1))

        return structure

    @staticmethod
    def _build_analysis(
        code: str, pragmas: list[str], pragma_docs: dict[str, str],
        structure: dict, language: str,
    ) -> list[str]:
        """Build the analysis output for LLM synthesis."""
        lang_label = {"hls": "HLS (C/C++)", "verilog": "Verilog", "unknown": "Unknown"}[language]

        lines = [
            f"## 代码分析 — 语言: {lang_label}",
            "",
            "### 源代码",
            "```cpp" if language == "hls" else "```verilog",
            code[:600],
            "```",
            "",
        ]

        if pragmas:
            lines.append("### 检测到的 HLS Pragma")
            lines.append(f"共 {len(pragmas)} 个: {', '.join(pragmas)}")
            lines.append("")
            for p in pragmas:
                lines.append(f"#### `#pragma HLS {p}`")
                if pragma_docs.get(p):
                    lines.append(f"> {pragma_docs[p][:250]}")
                lines.append("")

        if structure["functions"]:
            lines.append("### 函数")
            for f in structure["functions"]:
                lines.append(f"- `{f}()`")

        if structure["loops"]:
            lines.append(f"\n### 循环 ({len(structure['loops'])} 个)")
            for lp in structure["loops"][:5]:
                lines.append(f"- `{lp}`")

        if structure["interfaces"]:
            lines.append(f"\n### 接口端口")
            for iface in structure["interfaces"]:
                lines.append(f"- `{iface}`")

        if structure["arrays"]:
            lines.append(f"\n### 数组/缓冲区")
            for arr in structure["arrays"]:
                lines.append(f"- `{arr}`")

        lines.append("")
        lines.append("请根据以上分析结果，用中文逐行解释代码的功能、每个pragma的作用，以及数据流设计意图。")
        return lines
