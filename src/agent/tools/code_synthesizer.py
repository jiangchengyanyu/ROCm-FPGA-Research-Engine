"""Code synthesizer tool — RAG-enhanced HLS/Verilog code generation from NL descriptions."""

from src.agent.tools.base import BaseTool, ToolResult
from src.rag.retriever import Retriever


class CodeSynthesizerTool(BaseTool):
    name = "synthesize_code"
    description = (
        "根据自然语言描述生成HLS/Verilog代码。当用户要求'写一个...的代码'、"
        "'生成一个...的HLS实现'、'帮我实现一个...'等需要从头生成代码时使用。"
        "与analyze_code（搜索已有示例）不同，此工具生成新的、符合用户需求的完整代码。"
        "涵盖：矩阵运算、卷积、FIR/FFT、数据流管道、AXI接口实现、DMA设计等。"
    )

    def __init__(self, retriever: Retriever | None = None) -> None:
        self._retriever = retriever
        self._code_retriever: Retriever | None = None
        self._doc_retriever: Retriever | None = None

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(collection_name="fpga_code", top_k=3)
        return self._retriever

    async def execute(self, query: str = "", **kwargs) -> ToolResult:
        """Synthesize HLS code from a natural language description.

        The query should describe what code to generate, including:
        - Operation (matrix multiply, convolution, FFT, etc.)
        - Interface type (AXI4-Stream, AXI Master, BRAM, etc.)
        - Data types (int, float, ap_int, ap_fixed)
        - Optimizations (pipeline, unroll, array_partition, dataflow)
        """
        if not query.strip():
            return ToolResult(
                success=False, content="",
                error="synthesize_code requires a description of what code to generate.",
            )

        # Search code examples for similar patterns
        code_examples = await self._search_code_examples(query)

        # Search docs for relevant pragmas
        pragma_docs = await self._search_pragma_docs(query)

        # Build the synthesis prompt
        prompt = self._build_synthesis_prompt(query, code_examples, pragma_docs)

        return ToolResult(
            success=True,
            content=prompt,
            metadata={
                "code_examples_found": len(code_examples.split("---")) if code_examples else 0,
                "pragma_docs_found": len(pragma_docs.split("---")) if pragma_docs else 0,
            },
        )

    async def _search_code_examples(self, query: str) -> str:
        """Search for relevant HLS code examples."""
        try:
            results = self.retriever.search(query, top_k=3, use_rerank=True)
        except Exception:
            return ""

        if not results:
            return ""

        lines = []
        for i, r in enumerate(results, 1):
            src = r.metadata.get("source_file", "unknown")
            lines.append(f"参考示例 {i} (来源: {src}):")
            lines.append("```cpp")
            lines.append(r.text[:500])
            lines.append("```")
            lines.append("")
        return "\n".join(lines)

    async def _search_pragma_docs(self, query: str) -> str:
        """Search for relevant pragma documentation."""
        try:
            if self._doc_retriever is None:
                self._doc_retriever = Retriever(collection_name="fpga_docs", top_k=3)
            results = self._doc_retriever.search(query, top_k=3, use_rerank=True)
        except Exception:
            return ""

        if not results:
            return ""

        lines = []
        for r in results[:3]:
            lines.append(f"Pragma文档 (来源: {r.metadata.get('source_file', '?')}):")
            lines.append(r.text[:300])
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _build_synthesis_prompt(query: str, code_examples: str, pragma_docs: str) -> str:
        """Build the final synthesis prompt for the LLM."""
        parts = [
            f"## 代码生成请求",
            f"用户需求: {query}",
            "",
            "请根据以上需求生成完整的、可综合的HLS代码。",
        ]

        if code_examples:
            parts.append(f"\n### 相关代码参考\n{code_examples}")
        else:
            parts.append("\n(未找到相关代码示例，请根据FPGA HLS最佳实践生成)")

        if pragma_docs:
            parts.append(f"\n### 相关Pragma文档\n{pragma_docs}")

        parts.extend([
            "\n### 代码生成规则",
            "- 使用C/C++语法编写HLS函数",
            "- 包含完整的函数签名、参数类型和返回类型",
            "- 为每个循环添加适当的 `#pragma HLS` 优化指令",
            "- 为顶层接口添加 `#pragma HLS INTERFACE` 配置",
            "- 使用 ap_int/ap_fixed 类型表示位宽（需要时）",
            "- 添加关键注释说明设计意图",
            "- 确保代码可以直接复制到 Vitis HLS 中使用",
            "- 代码用 ```cpp ``` 包裹",
            "",
            "现在输出 Final Answer: 开头的中文回答，其中包含完整的HLS代码。",
        ])

        return "\n".join(parts)
