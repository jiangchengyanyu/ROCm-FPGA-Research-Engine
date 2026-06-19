"""Knowledge graph tool — visualize relationships across papers, code, and docs."""

import re

from src.agent.tools.base import BaseTool, ToolResult
from src.rag.retriever import Retriever


class KnowledgeGraphTool(BaseTool):
    name = "explore_knowledge_graph"
    description = (
        "探索知识图谱，可视化论文、方法、代码和文档之间的关系。"
        "当用户询问'这些论文和代码有什么关系'、'这个领域的研究脉络是怎样的'、"
        "'展示XX方法的知识结构'、'画出XX的知识图谱'、'梳理XX的研究现状'时使用。"
        "返回可渲染的Mermaid图+文字分析。"
    )

    def __init__(self, retriever: Retriever | None = None) -> None:
        self._retriever = retriever

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(collection_name="fpga_papers", top_k=5)
        return self._retriever

    async def execute(self, query: str = "", **kwargs) -> ToolResult:
        """Generate a knowledge graph for a research topic.

        Searches across papers, code, and docs, then builds a Mermaid graph
        showing entities and their relationships.
        """
        if not query.strip():
            return ToolResult(
                success=False, content="",
                error="explore_knowledge_graph requires a topic or question.",
            )

        # Search across all collections
        papers = await self._search_collection(query, "fpga_papers", 3)
        code_hits = await self._search_collection(query, "fpga_code", 3)
        doc_hits = await self._search_collection(query, "fpga_docs", 3)

        if not papers and not code_hits and not doc_hits:
            return ToolResult(
                success=True,
                content=f"未找到与 '{query}' 相关的资料，无法构建知识图谱。",
            )

        # Build knowledge graph
        graph = self._build_graph(query, papers, code_hits, doc_hits)

        return ToolResult(
            success=True,
            content=graph,
            metadata={
                "papers": len(papers),
                "code_samples": len(code_hits),
                "docs": len(doc_hits),
            },
        )

    async def _search_collection(self, query: str, collection: str, top_k: int) -> list[dict]:
        """Search a collection and return simplified results."""
        try:
            ret = Retriever(collection_name=collection, top_k=top_k)
            results = ret.search(query, top_k=top_k, use_rerank=True)
        except Exception:
            return []

        return [
            {
                "id": r.doc_id[:20],
                "source": r.metadata.get("source_file", "?")[:40],
                "title": r.metadata.get("title", "")[:60],
                "doc_type": r.metadata.get("doc_type", "?"),
                "text": r.text[:100],
            }
            for r in results
        ]

    def _build_graph(
        self, query: str, papers: list[dict], code_hits: list[dict], doc_hits: list[dict],
    ) -> str:
        """Build a Mermaid graph diagram from search results."""
        lines = ["## 知识图谱\n"]

        # ── Mermaid diagram ──
        lines.append("```mermaid")
        lines.append("graph TD")
        lines.append(f"  Q[用户问题: {query[:30]}...]")
        lines.append("")

        node_id = 0

        def add_node(label: str, prefix: str, style_class: str) -> str:
            nonlocal node_id
            node_id += 1
            nid = f"{prefix}{node_id}"
            lines.append(f"  {nid}[{label}]" + style_class)
            return nid

        # Papers as source nodes
        paper_nodes = []
        for p in papers:
            title = p.get("title", "") or p.get("source", "论文")
            title_short = title[:25]
            nid = add_node(title_short, "P", ":::paper")
            paper_nodes.append((nid, p))
            lines.append(f"  Q --> {nid}")

        # Code samples
        code_nodes = []
        for c in code_hits:
            src = c.get("source", "代码")[:25]
            nid = add_node(src, "C", ":::code")
            code_nodes.append((nid, c))
            # Connect to relevant papers
            if paper_nodes:
                lines.append(f"  {paper_nodes[0][0]} --> {nid}")

        # Doc references
        doc_nodes = []
        for d in doc_hits:
            src = d.get("source", "文档")[:25]
            nid = add_node(src, "D", ":::doc")
            doc_nodes.append((nid, d))
            if code_nodes:
                lines.append(f"  {code_nodes[0][0]} --> {nid}")

        # Style classes
        lines.append("")
        lines.append("  classDef paper fill:#e1f5fe,stroke:#0288d1")
        lines.append("  classDef code fill:#e8f5e9,stroke:#388e3c")
        lines.append("  classDef doc fill:#fff3e0,stroke:#f57c00")
        lines.append("```")

        # ── Textual analysis ──
        lines.append("")
        lines.append("### 节点详情")
        lines.append("")

        if papers:
            lines.append("**📄 论文节点** (蓝色)")
            for i, (nid, p) in enumerate(paper_nodes, 1):
                src = p.get("source", "?")
                title = p.get("title", "")
                lines.append(f"- {nid}: {src}")
                if title and title != src:
                    lines.append(f"  _{title}_")
            lines.append("")

        if code_hits:
            lines.append("**💻 代码节点** (绿色)")
            for i, (nid, c) in enumerate(code_nodes, 1):
                lines.append(f"- {nid}: {c.get('source', '?')}")
            lines.append("")

        if doc_hits:
            lines.append("**📖 文档节点** (橙色)")
            for i, (nid, d) in enumerate(doc_nodes, 1):
                lines.append(f"- {nid}: {d.get('source', '?')}")
            lines.append("")

        lines.append("请基于以上知识图谱，用中文分析这个领域的研究脉络："
                       "主要研究方向、核心技术方法、代表性工作之间的联系。")

        return "\n".join(lines)

    @staticmethod
    def _extract_pragma_mentions(text: str) -> list[str]:
        """Extract pragma names from text for cross-referencing."""
        return re.findall(r"#pragma\s+HLS\s+(\w+)", text, re.IGNORECASE)

    @staticmethod
    def _extract_method_keywords(text: str) -> list[str]:
        """Extract method-related keywords."""
        keywords = [
            "pipeline", "dataflow", "unroll", "partition", "stream",
            "AXI", "burst", "ping-pong", "double buffer", "loop flatten",
            "quantization", "pruning", "sparse", "data reuse", "tiling",
        ]
        found = []
        for kw in keywords:
            if kw.lower() in text.lower():
                found.append(kw)
        return found[:5]
