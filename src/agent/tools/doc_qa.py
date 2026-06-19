"""Document QA tool — answer questions based on AMD/Xilinx official manuals."""

from src.agent.tools.base import BaseTool, ToolResult
from src.rag.retriever import Retriever


class DocQATool(BaseTool):
    name = "ask_documentation"
    description = (
        "搜索AMD/Xilinx官方文档（UG1399 Vitis HLS用户指南、UG902 HLS Pragmas指南）。"
        "当用户询问'怎么做'、'如何优化'、'加速方法'、'配置方法'、'最佳实践'、"
        "'有什么技巧'、'怎么设置'等实操优化问题时，必须使用此工具。"
        "涵盖：HLS综合优化、pragma用法、接口配置、数据流、流水线、数组分割、循环展开等方法论。"
    )

    def __init__(self, retriever: Retriever | None = None) -> None:
        self._retriever = retriever

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(collection_name="fpga_docs")
        return self._retriever

    async def execute(self, query: str = "", **kwargs) -> ToolResult:
        if not query.strip():
            return ToolResult(
                success=False, content="",
                error="ask_documentation requires a 'query' parameter.",
            )

        try:
            results = self.retriever.search(query, top_k=3, use_rerank=True)
        except Exception as e:
            return ToolResult(success=False, content="", error=f"Search failed: {e}")

        if not results:
            return ToolResult(
                success=True,
                content="No matching documentation found for your query.",
            )

        lines = [f"Found {len(results)} relevant documentation excerpts:\n"]
        for i, r in enumerate(results, 1):
            src = r.metadata.get("source_file", "unknown")
            lines.append(f"[{i}] Source: {src}")
            lines.append(f"    Content: {r.text[:300]}")
            lines.append("")

        return ToolResult(
            success=True,
            content="\n".join(lines),
            metadata={"count": len(results)},
        )
