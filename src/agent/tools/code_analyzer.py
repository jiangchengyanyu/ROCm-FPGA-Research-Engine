"""Code analysis tool — search HLS/Verilog examples and analyze patterns."""

from src.agent.tools.base import BaseTool, ToolResult
from src.rag.retriever import Retriever


class CodeAnalyzerTool(BaseTool):
    name = "analyze_code"
    description = (
        "搜索已有代码库中的FPGA HLS/Verilog示例代码。仅在用户说'给个例子'、'看看官方的代码'"
        "'有没有现成的参考'、'搜一下代码示例'等需要查看已有代码时使用。"
        "注意：如果用户要求'写代码'、'生成代码'、'实现一个'等需要创建新代码，请改用 synthesize_code。"
        "涵盖：Xilinx官方示例、HLS pragma示例、AXI接口代码、数据流实现等。"
    )

    def __init__(self, retriever: Retriever | None = None) -> None:
        self._retriever = retriever

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(collection_name="fpga_code")
        return self._retriever

    async def execute(self, query: str = "", **kwargs) -> ToolResult:
        if not query.strip():
            return ToolResult(
                success=False, content="",
                error="analyze_code requires a 'query' parameter.",
            )

        try:
            results = self.retriever.search(query, top_k=3, use_rerank=True)
        except Exception as e:
            return ToolResult(success=False, content="", error=f"Search failed: {e}")

        if not results:
            return ToolResult(
                success=True,
                content="No matching code examples found for your query.",
            )

        lines = [f"Found {len(results)} relevant code examples:\n"]
        for i, r in enumerate(results, 1):
            src = r.metadata.get("source_file", "unknown")
            lang = r.metadata.get("language", "unknown")
            lines.append(f"[{i}] File: {src}  (language: {lang})")
            lines.append("```")
            lines.append(r.text[:400])
            lines.append("```")
            lines.append("")

        return ToolResult(
            success=True,
            content="\n".join(lines),
            metadata={"count": len(results)},
        )
