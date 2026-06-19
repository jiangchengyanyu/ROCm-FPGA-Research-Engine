"""Paper search tool — queries the FPGA research paper vector database."""

from src.agent.tools.base import BaseTool, ToolResult
from src.rag.retriever import Retriever


class PaperSearchTool(BaseTool):
    name = "search_papers"
    description = (
        "搜索FPGA学术研究论文。仅在用户询问'有什么论文'、'最新研究'、'state of the art'、"
        "'有人做过吗'、'学术界怎么做'等学术研究相关问题时使用。"
        "不要用于询问优化方法、工具使用、代码编写等实际问题——这些问题应该用ask_documentation或analyze_code。"
    )

    def __init__(self, retriever: Retriever | None = None) -> None:
        self._retriever = retriever

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever()
        return self._retriever

    async def execute(self, query: str = "", **kwargs) -> ToolResult:
        if not query.strip():
            return ToolResult(
                success=False, content="",
                error="search_papers requires a 'query' parameter.",
            )

        try:
            results = self.retriever.search(query, top_k=3, use_rerank=True)
        except Exception as e:
            return ToolResult(success=False, content="", error=f"Search failed: {e}")

        if not results:
            return ToolResult(
                success=True, content="No matching papers found for your query."
            )

        lines = [f"Found {len(results)} relevant paper excerpts. "
                  "Cite papers by their filename — do NOT fabricate author names.\n"]
        for i, r in enumerate(results, 1):
            src = r.metadata.get("source_file", "unknown")
            title = r.metadata.get("title", "")
            year = r.metadata.get("year", "")
            authors = r.metadata.get("authors", "")
            heading = r.metadata.get("heading", "")

            lines.append(f"[{i}] File: {src}")
            if year:
                lines.append(f"    Year: {year}")
            if title:
                lines.append(f"    Title: {title}")
            if authors:
                lines.append(f"    Authors: {authors}")
            if heading:
                lines.append(f"    Section: {heading}")
            lines.append(f"    Excerpt: {r.text[:200]}")
            lines.append("")

        return ToolResult(
            success=True,
            content="\n".join(lines),
            metadata={"count": len(results)},
        )
