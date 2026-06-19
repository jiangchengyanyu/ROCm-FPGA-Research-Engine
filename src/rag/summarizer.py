"""Paper summarizer — auto-extract key contributions and find related papers."""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from src.models.llm import LLM
from src.rag.retriever import Retriever


SUMMARIZE_PROMPT = """你是一个FPGA学术论文分析助手。请根据以下论文内容，提取4个关键要素。

论文标题: {title}
论文内容（前2000字符）:
{content}

请用中文回答（JSON格式）：
{{
  "problem": "论文要解决的问题（1-2句话）",
  "method": "采用的核心方法或架构（2-3句话）",
  "results": "关键实验结果和性能指标（2-3句话）",
  "innovation": "主要创新点（1-2句话）"
}}

只输出JSON，不要其他内容。"""

RELATED_PROMPT = """以下是一篇新论文的摘要信息：

标题: {title}
问题: {problem}
方法: {method}

在已有的论文库中搜索相关论文，然后判断以下论文是否与新论文相关：

已有论文:
{related_papers}

请用中文回答（JSON格式）：
{{
  "most_related": "最相关的已有论文（文件名），没有写null",
  "relationship": "与新论文的关系说明（1-2句话）",
  "novelty_compared": "相比已有论文，新论文的独特之处（1-2句话）"
}}

只输出JSON。"""


@dataclass
class PaperSummary:
    title: str = ""
    authors: str = ""
    year: str = ""
    problem: str = ""
    method: str = ""
    results: str = ""
    innovation: str = ""
    most_related: str = ""
    relationship: str = ""
    novelty_compared: str = ""
    chunks_ingested: int = 0

    def to_markdown(self) -> str:
        lines = [
            f"## 📄 {self.title}",
            "",
        ]
        if self.authors:
            lines.append(f"**作者**: {self.authors}")
        if self.year:
            lines.append(f"**年份**: {self.year}")
        lines.append("")
        lines.append(f"### 🔍 问题")
        lines.append(self.problem)
        lines.append("")
        lines.append(f"### ⚙️ 方法")
        lines.append(self.method)
        lines.append("")
        lines.append(f"### 📊 结果")
        lines.append(self.results)
        lines.append("")
        lines.append(f"### 💡 创新点")
        lines.append(self.innovation)

        if self.most_related:
            lines.append("")
            lines.append(f"### 🔗 关联已有论文")
            lines.append(f"**最相关**: {self.most_related}")
            lines.append(f"**关系**: {self.relationship}")
            lines.append(f"**新论文独特处**: {self.novelty_compared}")

        if self.chunks_ingested:
            lines.append("")
            lines.append(f"*已入库，{self.chunks_ingested} chunks*")

        return "\n".join(lines)


class PaperSummarizer:
    """Analyze a paper PDF and produce a structured summary."""

    def __init__(self, llm: LLM | None = None) -> None:
        self.llm = llm or LLM.from_yaml()

    async def summarize(self, pdf_path: str, retriever: Retriever | None = None) -> PaperSummary:
        """Generate a structured summary of a paper.

        Args:
            pdf_path: Path to the PDF file.
            retriever: Optional retriever for finding related papers.

        Returns:
            PaperSummary with extracted information.
        """
        # Extract text
        text = _extract_pdf_text(pdf_path)

        # Extract metadata
        title, authors, year = _extract_basic_meta(pdf_path, text)

        # LLM summarization
        content_preview = text[:2000]
        prompt = SUMMARIZE_PROMPT.format(title=title, content=content_preview)

        import json
        loop = asyncio.get_event_loop()
        try:
            response = await loop.run_in_executor(
                None, lambda: self.llm.generate(prompt, max_tokens=512),
            )
            result = _parse_json_response(response)
        except Exception:
            result = {}

        summary = PaperSummary(
            title=result.get("title", title),
            authors=authors,
            year=year,
            problem=result.get("problem", "未能提取"),
            method=result.get("method", "未能提取"),
            results=result.get("results", "未能提取"),
            innovation=result.get("innovation", "未能提取"),
        )

        # Find related papers
        if retriever and title:
            try:
                related_hits = retriever.search(title, top_k=3)
                if related_hits:
                    related_texts = "\n".join(
                        f"- {r.metadata.get('source_file', '?')}: {r.metadata.get('title', r.text[:80])}"
                        for r in related_hits
                    )
                    rel_prompt = RELATED_PROMPT.format(
                        title=title, problem=summary.problem,
                        method=summary.method, related_papers=related_texts,
                    )
                    rel_response = await loop.run_in_executor(
                        None, lambda: self.llm.generate(rel_prompt, max_tokens=256),
                    )
                    rel_result = _parse_json_response(rel_response)
                    summary.most_related = rel_result.get("most_related", "")
                    summary.relationship = rel_result.get("relationship", "")
                    summary.novelty_compared = rel_result.get("novelty_compared", "")
            except Exception:
                pass

        return summary


# ── Helpers ─────────────────────────────────────────────────────

def _extract_pdf_text(pdf_path: str) -> str:
    try:
        import fitz
        doc = fitz.open(pdf_path)
        text = "\n\n".join(page.get_text() for page in doc)
        doc.close()
        return text
    except Exception:
        return ""


def _extract_basic_meta(pdf_path: str, text: str) -> tuple[str, str, str]:
    """Extract title, authors, year from PDF."""
    import re
    fp = Path(pdf_path)
    title = ""
    authors = ""
    year = ""

    # Try PDF metadata
    try:
        import fitz
        doc = fitz.open(pdf_path)
        meta = doc.metadata
        doc.close()
        if meta.get("title"):
            title = meta["title"].strip()
        if meta.get("author"):
            authors = meta["author"].strip()
    except Exception:
        pass

    # Text fallback
    if not title:
        for line in text.strip().split("\n")[:5]:
            clean = line.strip()
            if 15 < len(clean) < 300:
                title = clean
                break
    if not authors:
        for i, line in enumerate(text.strip().split("\n")[:8]):
            clean = line.strip()
            if not clean or len(clean) < 5:
                continue
            if clean.lower().startswith(("abstract", "introduction", "http", "arxiv")):
                continue
            if 10 < len(clean) < 500 and "," in clean and i >= 1:
                authors = clean
                break
    yr = re.search(r"(19|20)\d{2}", text[:2000])
    if yr:
        year = yr.group()

    return title, authors, year


def _parse_json_response(text: str) -> dict:
    """Extract JSON from an LLM response, handling markdown fences."""
    import json
    import re

    # Try markdown code block
    m = re.search(r"```(?:json)?\s*(\{.+?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # Try bare JSON
    m = re.search(r"\{[^{}]*\}", text)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

    return {}
