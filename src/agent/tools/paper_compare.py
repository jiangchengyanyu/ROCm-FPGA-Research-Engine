"""Paper comparison tool — side-by-side comparison of two research papers."""

import re

from src.agent.tools.base import BaseTool, ToolResult
from src.rag.retriever import Retriever


class PaperCompareTool(BaseTool):
    name = "compare_papers"
    description = (
        "对比两篇FPGA/EDA领域的学术论文。当用户询问'这两篇论文有什么区别'、"
        "'对比论文A和论文B'、'XX方法和YY方法哪个更好'时使用。"
        "输入为两篇论文的标题/文件名/关键描述，工具自动检索并生成对比报告。"
        "对比维度：研究问题、方法、实验结果、创新点、适用场景。"
    )

    def __init__(self, retriever: Retriever | None = None) -> None:
        self._retriever = retriever

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(collection_name="fpga_papers", top_k=5)
        return self._retriever

    async def execute(self, query: str = "", **kwargs) -> ToolResult:
        paper_a = kwargs.get("paper_a", "")
        paper_b = kwargs.get("paper_b", "")

        # Parse from query if not provided as kwargs
        if not paper_a or not paper_b:
            paper_a, paper_b = self._parse_query(query)

        if not paper_a or not paper_b:
            return ToolResult(
                success=False, content="",
                error="compare_papers requires two paper identifiers. "
                      "Use: compare_papers(paper_a='...', paper_b='...') or "
                      "describe both papers in the query.",
            )

        # Search for both papers
        results_a = await self._search_paper(paper_a)
        results_b = await self._search_paper(paper_b)

        report = self._build_comparison(paper_a, paper_b, results_a, results_b)

        return ToolResult(
            success=True,
            content=report,
            metadata={
                "paper_a_hits": len(results_a),
                "paper_b_hits": len(results_b),
            },
        )

    @staticmethod
    def _parse_query(query: str) -> tuple[str, str]:
        """Parse two paper identifiers from a query."""
        query = query.strip()

        # Try explicit separators
        for sep in [" vs ", " VS ", " vs. ", " 对比 ", " 比较 ", " and ", " 和 "]:
            if sep in query:
                parts = query.split(sep, 1)
                return parts[0].strip(), parts[1].strip()

        # Try numbered format: "1. PaperA  2. PaperB"
        numbered = re.findall(r"\d+[\.\)]\s*(.+?)(?=\d+[\.\)]|$)", query)
        if len(numbered) >= 2:
            return numbered[0].strip(), numbered[1].strip()

        return "", ""

    async def _search_paper(self, query: str) -> list[dict]:
        """Search for a paper and return simplified results."""
        try:
            results = self.retriever.search(query, top_k=3, use_rerank=True)
        except Exception:
            return []

        return [
            {
                "id": r.doc_id[:20],
                "source": r.metadata.get("source_file", "?"),
                "title": r.metadata.get("title", ""),
                "year": r.metadata.get("year", ""),
                "authors": r.metadata.get("authors", ""),
                "text": r.text[:300],
            }
            for r in results
        ]

    @staticmethod
    def _build_comparison(
        paper_a: str, paper_b: str,
        results_a: list[dict], results_b: list[dict],
    ) -> str:
        """Build a side-by-side comparison report."""
        lines = [f"## 论文对比: {paper_a}  vs  {paper_b}\n"]

        # ── Basic info table ──
        lines.append("### 基本信息对比")
        lines.append("")
        lines.append("| 维度 | 论文 A | 论文 B |")
        lines.append("| :--- | :--- | :--- |")

        info_a = results_a[0] if results_a else {}
        info_b = results_b[0] if results_b else {}

        def cell(info, key, default="?"):
            val = info.get(key, "")
            return str(val)[:60] if val else default

        lines.append(f"| 检索匹配 | {'✓' if results_a else '✗ 未找到'} | {'✓' if results_b else '✗ 未找到'} |")
        lines.append(f"| 标题 | {cell(info_a, 'title', paper_a)} | {cell(info_b, 'title', paper_b)} |")
        lines.append(f"| 年份 | {cell(info_a, 'year')} | {cell(info_b, 'year')} |")
        lines.append(f"| 作者 | {cell(info_a, 'authors')} | {cell(info_b, 'authors')} |")
        lines.append("")

        # ── Content comparison ──
        lines.append("### 内容摘要对比")
        lines.append("")

        if results_a:
            lines.append(f"**论文 A** (来源: {info_a.get('source', '?')})")
            lines.append(f"> {info_a.get('text', '无内容')[:200]}")
            lines.append("")

        if results_b:
            lines.append(f"**论文 B** (来源: {info_b.get('source', '?')})")
            lines.append(f"> {info_b.get('text', '无内容')[:200]}")
            lines.append("")

        # ── Cross analysis ──
        lines.append("### 关键维度分析")
        lines.append("")
        lines.append(
            "请基于以上检索结果，从以下维度对比分析两篇论文：\n"
            "- **研究问题**: 各自解决什么核心问题？问题是否相似/互补/无关？\n"
            "- **技术方法**: 使用了哪些关键技术？方法论的差异在哪里？\n"
            "- **实验结果**: 性能指标如何？在什么条件下比较？\n"
            "- **创新点**: 各自的独到贡献是什么？\n"
            "- **适用场景**: 分别适合什么样的应用背景？\n"
            "- **局限性**: 各自的方法有哪些不足？"
        )
        lines.append("")

        # ── Verdict ──
        lines.append("### 综合评价")
        lines.append("")
        if results_a and results_b:
            lines.append("请基于对比结果给出综合评价：两篇论文的关系（竞争/互补/演进）、各自的优势场景、值得关注的后续工作。")
        elif results_a:
            lines.append(f"仅找到论文 A ({paper_a}) 的相关资料，无法进行完整对比。请确认论文 B 的标题是否准确。")
        elif results_b:
            lines.append(f"仅找到论文 B ({paper_b}) 的相关资料，无法进行完整对比。请确认论文 A 的标题是否准确。")
        else:
            lines.append("未找到相关论文资料。请提供更准确的论文标题或文件名。")

        return "\n".join(lines)
