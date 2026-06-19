"""Design advisor tool — multi-source search for FPGA design recommendations."""

from src.agent.tools.base import BaseTool, ToolResult
from src.rag.retriever import Retriever

COLLECTIONS = [
    ("fpga_papers", "论文"),
    ("fpga_code", "代码示例"),
    ("fpga_docs", "官方文档"),
]


class DesignAdvisorTool(BaseTool):
    name = "generate_design_advice"
    description = (
        "综合FPGA加速器设计方案建议。当用户提出高层次的设计需求时使用"
        "（如'设计一个低延迟Transformer推理加速器'、'做图像识别的FPGA加速方案'、"
        "'如何设计一个可扩展的多FPGA集群'）。此工具同时搜索论文、代码和文档，给出设计路线图。"
        "注意：如果用户只需要写一段具体的HLS代码，请使用 synthesize_code 工具。"
        "如果用户只需要搜索论文，请使用 search_papers 工具。"
    )

    def __init__(self, retriever: Retriever | None = None) -> None:
        self._retriever = retriever

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(collection_name="fpga_papers", top_k=2)
        return self._retriever

    async def execute(self, query: str = "", **kwargs) -> ToolResult:
        if not query.strip():
            return ToolResult(
                success=False, content="",
                error="generate_design_advice requires a 'query' parameter.",
            )

        try:
            results = self.retriever.search_all(query, top_k=6, use_rerank=True)
        except Exception as e:
            return ToolResult(success=False, content="", error=f"Search failed: {e}")

        if not results:
            return ToolResult(
                success=True,
                content="未找到与你的设计需求相关的资料。请尝试更具体地描述你的设计目标。",
            )

        # Group results by source type
        groups: dict[str, list] = {}
        for r in results:
            src = r.metadata.get("source_file", "unknown")
            dtype = r.metadata.get("doc_type", "unknown")
            key = {
                "paper": "论文研究",
                "code": "代码示例",
                "official_doc": "官方文档",
            }.get(dtype, "其他资料")
            groups.setdefault(key, []).append((src, r))

        lines = ["以下是从知识库中找到的相关设计资料：\n"]
        for group_name, items in groups.items():
            lines.append(f"## {group_name}")
            for j, (src, r) in enumerate(items, 1):
                title = r.metadata.get("title", "")
                lines.append(f"  [{j}] {src}")
                if title:
                    lines.append(f"      标题: {title[:80]}")
                lines.append(f"      内容: {r.text[:200]}")
                lines.append("")

        return ToolResult(
            success=True,
            content="\n".join(lines),
            metadata={"count": len(results), "groups": list(groups.keys())},
        )
