"""Automatic knowledge-base updater for recent FPGA/AI papers.

The updater keeps the competition demo fresh:
  1. query ArXiv for recent FPGA accelerator papers,
  2. deduplicate by arxiv_id,
  3. download PDFs into data/papers,
  4. optionally ingest them into ChromaDB through IngestionManager,
  5. write a machine-readable update report for the UI and paper.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib


ARXIV_API = "https://export.arxiv.org/api/query"
DEFAULT_KEYWORDS = [
    "FPGA large language model accelerator",
    "FPGA transformer accelerator",
    "FPGA neural network quantization accelerator",
    "Vitis HLS AI accelerator",
    "FPGA sparse attention accelerator",
]


@dataclass
class UpdateCandidate:
    title: str
    authors: list[str]
    summary: str
    arxiv_id: str
    published: str
    updated: str
    keyword: str
    pdf_url: str
    year: str = ""
    source: str = "arxiv"
    url: str = ""

    @property
    def age_days(self) -> int:
        stamp = self.updated or self.published
        try:
            dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            return max((datetime.now(timezone.utc) - dt).days, 0)
        except ValueError:
            return 99999


@dataclass
class UpdateItem:
    title: str
    arxiv_id: str
    keyword: str
    status: str
    file: str = ""
    chunks: int = 0
    reason: str = ""


@dataclass
class UpdateReport:
    started_at: str
    finished_at: str = ""
    searched_keywords: list[str] = field(default_factory=list)
    candidates: int = 0
    downloaded: int = 0
    ingested: int = 0
    skipped: int = 0
    failed: int = 0
    items: list[UpdateItem] = field(default_factory=list)

    def finish(self) -> None:
        self.finished_at = datetime.now().isoformat(timespec="seconds")

    def to_dict(self) -> dict:
        data = asdict(self)
        return data

    def to_markdown(self, limit: int = 8) -> str:
        lines = [
            "### Knowledge update",
            f"- Time: {self.finished_at or self.started_at}",
            f"- Keywords: {', '.join(self.searched_keywords)}",
            f"- Candidates: {self.candidates}",
            f"- Downloaded: {self.downloaded}",
            f"- Ingested: {self.ingested}",
            f"- Skipped: {self.skipped}",
            f"- Failed: {self.failed}",
        ]
        if self.items:
            lines.append("")
            lines.append("| Status | Paper | Keyword | Chunks |")
            lines.append("|---|---|---|---:|")
            for item in self.items[:limit]:
                title = item.title.replace("|", " ")[:80]
                lines.append(f"| {item.status} | {title} | {item.keyword} | {item.chunks} |")
        return "\n".join(lines)


class KnowledgeUpdater:
    """Fetches recent public papers and optionally ingests them."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        papers_dir: str | Path = "data/papers",
        index_path: str | Path = "data/papers/papers_index.json",
        report_path: str | Path = "data/update_report.json",
        history_path: str | Path = "data/update_history.jsonl",
        pending_dir: str | Path = "data/pending_review",
    ) -> None:
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent.parent
        self.papers_dir = self._resolve(papers_dir)
        self.index_path = self._resolve(index_path)
        self.report_path = self._resolve(report_path)
        self.history_path = self._resolve(history_path)
        self.pending_dir = self._resolve(pending_dir)
        self._arxiv_unavailable = False
        self._semantic_unavailable = False

    def _resolve(self, path: str | Path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else self.project_root / p

    def update(
        self,
        keywords: list[str] | None = None,
        max_per_keyword: int = 3,
        days_back: int = 120,
        download: bool = True,
        ingest: bool = False,
        mode: str | None = None,
    ) -> UpdateReport:
        """Run a full update pass.

        Args:
            keywords: Search phrases. Defaults to FPGA/AI accelerator topics.
            max_per_keyword: ArXiv results per keyword.
            days_back: Keep papers whose published/updated date is within this window.
            download: Download missing PDFs.
            ingest: Ingest newly downloaded PDFs into ChromaDB.
        """
        if mode:
            if mode == "discover_only":
                download, ingest = False, False
            elif mode == "download_only":
                download, ingest = True, False
            elif mode == "ingest":
                download, ingest = True, True
        keywords = keywords or DEFAULT_KEYWORDS
        report = UpdateReport(
            started_at=datetime.now().isoformat(timespec="seconds"),
            searched_keywords=keywords,
        )
        self.papers_dir.mkdir(parents=True, exist_ok=True)
        self.pending_dir.mkdir(parents=True, exist_ok=True)

        index = self._load_index()
        known_ids = {item.get("arxiv_id") for item in index if item.get("arxiv_id")}
        known_titles = {self._norm_title(item.get("title", "")) for item in index if item.get("title")}
        seen_this_run: set[str] = set()

        cutoff = datetime.now(timezone.utc) - timedelta(days=days_back)
        candidates: list[UpdateCandidate] = []
        for keyword in keywords:
            found = self.search_arxiv(keyword, max_results=max_per_keyword)
            for paper in found:
                if paper.arxiv_id in seen_this_run:
                    continue
                seen_this_run.add(paper.arxiv_id)
                if self._candidate_datetime(paper) < cutoff:
                    continue
                candidates.append(paper)
            time.sleep(1.0)

        if not candidates:
            for keyword in ["FPGA neural network accelerator", "FPGA AI accelerator", "Vitis HLS"]:
                found = self.search_crossref(keyword, max_results=max_per_keyword)
                for paper in found:
                    if paper.arxiv_id in seen_this_run:
                        continue
                    seen_this_run.add(paper.arxiv_id)
                    if self._candidate_datetime(paper) < cutoff:
                        continue
                    candidates.append(paper)
                if candidates:
                    break

        candidates.sort(key=lambda p: p.updated or p.published, reverse=True)
        report.candidates = len(candidates)

        for paper in candidates:
            norm_title = self._norm_title(paper.title)
            if paper.arxiv_id in known_ids or norm_title in known_titles:
                report.skipped += 1
                report.items.append(UpdateItem(
                    title=paper.title,
                    arxiv_id=paper.arxiv_id,
                    keyword=paper.keyword,
                    status="skip",
                    reason="already indexed",
                ))
                continue

            file_path = self.papers_dir / self._filename_for(paper)
            pending_path = self.pending_dir / self._filename_for(paper)
            item = UpdateItem(
                title=paper.title,
                arxiv_id=paper.arxiv_id,
                keyword=paper.keyword,
                status="found",
                file=str((pending_path if download else file_path).relative_to(self.project_root)),
            )

            if download and paper.pdf_url:
                ok = self.download_pdf(paper.pdf_url, pending_path)
                if not ok:
                    item.status = "failed"
                    item.reason = "download failed"
                    report.failed += 1
                    report.items.append(item)
                    continue
                item.status = "downloaded"
                report.downloaded += 1
                item.file = str(pending_path.relative_to(self.project_root))
            elif download and not paper.pdf_url:
                item.status = "metadata"
                item.reason = "no open PDF; indexing title/abstract only"

            index.append({
                "id": f"paper_{len(index) + 1:04d}",
                "title": paper.title,
                "authors": paper.authors,
                "summary": paper.summary,
                "year": paper.year,
                "source": paper.source,
                "arxiv_id": paper.arxiv_id,
                "keywords": [paper.keyword],
                "file": item.file,
                "ingested": False,
                "downloaded_at": datetime.now().isoformat(timespec="seconds"),
                "published": paper.published,
                "updated": paper.updated,
                "pending_review": bool(download and paper.pdf_url),
                "content_key": self._content_key(paper),
            })
            known_ids.add(paper.arxiv_id)
            known_titles.add(norm_title)

            if ingest and download and paper.pdf_url:
                final_path = self.papers_dir / pending_path.name
                try:
                    if pending_path.exists() and not final_path.exists():
                        pending_path.replace(final_path)
                    elif pending_path.exists() and final_path.exists():
                        pending_path.unlink()
                except Exception:
                    final_path = pending_path
                item.file = str(final_path.relative_to(self.project_root))
                index[-1]["file"] = item.file
                index[-1]["pending_review"] = False
                chunks = self._ingest_file(final_path)
                if chunks > 0:
                    item.status = "ingested"
                    item.chunks = chunks
                    report.ingested += 1
                    index[-1]["ingested"] = True
                    index[-1]["chunks"] = chunks
                else:
                    item.status = "downloaded"
                    item.reason = "ingest skipped or failed"
            elif ingest and paper.summary:
                chunks = self._ingest_candidate_text(paper)
                if chunks > 0:
                    item.status = "ingested_metadata"
                    item.chunks = chunks
                    report.ingested += 1
                    index[-1]["ingested"] = True
                    index[-1]["chunks"] = chunks

            report.items.append(item)

        self._save_index(index)
        report.finish()
        self._save_report(report)
        self._append_history(report)
        return report

    def search_arxiv(self, keyword: str, max_results: int = 5) -> list[UpdateCandidate]:
        if self._arxiv_unavailable:
            return self.search_semantic_scholar(keyword, max_results=max_results) or self.search_crossref(keyword, max_results=max_results)
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9+-]*", keyword)
        tokens = [t for t in tokens if len(t) > 1][:7]
        query = " AND ".join(f"all:{token}" for token in tokens) if tokens else f"all:{keyword}"
        params = urllib.parse.urlencode({
            "search_query": query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        })
        url = f"{ARXIV_API}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "FPGA-Knowledge-Agent/2.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except Exception:
            self._arxiv_unavailable = True
            return self.search_semantic_scholar(keyword, max_results=max_results) or self.search_crossref(keyword, max_results=max_results)

        ns = {
            "atom": "http://www.w3.org/2005/Atom",
        }
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            return []

        papers = []
        for entry in root.findall("atom:entry", ns):
            title = self._text(entry, "atom:title", ns).replace("\n", " ")
            title = re.sub(r"\s+", " ", title).strip()
            summary = self._text(entry, "atom:summary", ns).replace("\n", " ")
            summary = re.sub(r"\s+", " ", summary).strip()
            arxiv_abs = self._text(entry, "atom:id", ns)
            arxiv_id = arxiv_abs.split("/abs/")[-1] if "/abs/" in arxiv_abs else arxiv_abs
            authors = [
                self._text(author, "atom:name", ns)
                for author in entry.findall("atom:author", ns)
                if self._text(author, "atom:name", ns)
            ]
            published = self._text(entry, "atom:published", ns)
            updated = self._text(entry, "atom:updated", ns)
            year = (published or updated)[:4]
            if not title or not arxiv_id:
                continue
            papers.append(UpdateCandidate(
                title=title,
                authors=authors,
                summary=summary[:600],
                arxiv_id=arxiv_id,
                published=published,
                updated=updated,
                keyword=keyword,
                year=year,
                pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                url=arxiv_abs,
            ))
        if papers:
            return papers
        return self.search_semantic_scholar(keyword, max_results=max_results) or self.search_crossref(keyword, max_results=max_results)

    def search_semantic_scholar(self, keyword: str, max_results: int = 5) -> list[UpdateCandidate]:
        if self._semantic_unavailable:
            return []
        """Fallback paper discovery source.

        Semantic Scholar usually returns metadata even when no PDF is available.
        Those paper cards are still useful for route-to-paper discovery and
        competition demos; the updater can index abstracts when PDFs are absent.
        """
        params = urllib.parse.urlencode({
            "query": keyword,
            "limit": max_results,
            "fields": "title,abstract,year,authors,url,externalIds,publicationDate,openAccessPdf",
        })
        url = f"https://api.semanticscholar.org/graph/v1/paper/search?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "FPGA-Knowledge-Agent/2.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            self._semantic_unavailable = True
            return []

        papers = []
        for item in data.get("data", []) or []:
            title = (item.get("title") or "").strip()
            abstract = (item.get("abstract") or "").strip()
            paper_id = item.get("paperId") or ""
            if not title or not paper_id:
                continue
            authors = [a.get("name", "") for a in item.get("authors", []) if a.get("name")]
            year = str(item.get("year") or "")
            published = item.get("publicationDate") or (f"{year}-01-01T00:00:00Z" if year else "")
            external = item.get("externalIds", {}) or {}
            arxiv = external.get("ArXiv")
            candidate_id = arxiv if arxiv else f"s2:{paper_id}"
            pdf_url = ""
            pdf_data = item.get("openAccessPdf") or {}
            if isinstance(pdf_data, dict):
                pdf_url = pdf_data.get("url") or ""
            papers.append(UpdateCandidate(
                title=title,
                authors=authors,
                summary=abstract[:900],
                arxiv_id=candidate_id,
                published=published,
                updated=published,
                keyword=keyword,
                pdf_url=pdf_url,
                year=year,
                source="semantic_scholar",
                url=item.get("url") or "",
            ))
        return papers

    def search_crossref(self, keyword: str, max_results: int = 5) -> list[UpdateCandidate]:
        params = urllib.parse.urlencode({
            "query": keyword,
            "rows": max_results,
            "sort": "published",
            "order": "desc",
        })
        url = f"https://api.crossref.org/works?{params}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "FPGA-Knowledge-Agent/2.0 (mailto:demo@example.com)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            return []

        papers = []
        for item in (data.get("message", {}) or {}).get("items", []) or []:
            title_list = item.get("title") or []
            title = str(title_list[0]).strip() if title_list else ""
            if not title:
                continue
            doi = item.get("DOI") or item.get("URL") or title
            published = self._crossref_date(item)
            year = published[:4] if published else ""
            authors = []
            for author in item.get("author", [])[:8]:
                name = " ".join(part for part in [author.get("given", ""), author.get("family", "")] if part)
                if name:
                    authors.append(name)
            abstract = re.sub("<[^>]+>", "", item.get("abstract") or "").strip()
            if not abstract:
                container = ", ".join(item.get("container-title") or [])
                abstract = f"Crossref metadata record for {title}. Venue: {container}. DOI: {doi}."
            if not self._matches_keyword(keyword, f"{title} {abstract}"):
                continue
            papers.append(UpdateCandidate(
                title=title,
                authors=authors,
                summary=abstract[:900],
                arxiv_id=f"doi:{doi}",
                published=published,
                updated=published,
                keyword=keyword,
                pdf_url="",
                year=year,
                source="crossref",
                url=item.get("URL") or f"https://doi.org/{doi}",
            ))
        return papers

    @staticmethod
    def _matches_keyword(keyword: str, text: str) -> bool:
        keyword_tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9+-]*", keyword) if len(t) > 2]
        haystack = text.lower()
        if "fpga" in keyword.lower() and "fpga" not in haystack:
            return False
        hits = sum(1 for token in keyword_tokens if token in haystack)
        return hits >= max(1, min(3, len(keyword_tokens) // 2))

    def download_pdf(self, url: str, destination: Path) -> bool:
        if destination.exists() and destination.stat().st_size > 10000:
            return True
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FPGA-Knowledge-Agent/2.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                content = resp.read()
            if len(content) < 10000 or not content.startswith(b"%PDF"):
                return False
            destination.write_bytes(content)
            return True
        except Exception:
            if destination.exists():
                destination.unlink()
            return False

    def _ingest_file(self, file_path: Path) -> int:
        try:
            from src.rag.ingestion import IngestionManager
            manager = IngestionManager()
            result = asyncio.run(manager.add_file(str(file_path), doc_type="paper"))
            if result.success and not result.skipped:
                return result.chunks
            return 0
        except RuntimeError:
            # If already inside an event loop, fall back to a dedicated loop.
            loop = asyncio.new_event_loop()
            try:
                from src.rag.ingestion import IngestionManager
                result = loop.run_until_complete(IngestionManager().add_file(str(file_path), doc_type="paper"))
                return result.chunks if result.success and not result.skipped else 0
            except Exception:
                return 0
            finally:
                loop.close()
        except Exception:
            return 0

    def _ingest_candidate_text(self, paper: UpdateCandidate) -> int:
        text = (
            f"Title: {paper.title}\n"
            f"Authors: {', '.join(paper.authors)}\n"
            f"Year: {paper.year}\n"
            f"Source: {paper.source}\n"
            f"URL: {paper.url or paper.pdf_url}\n\n"
            f"Abstract:\n{paper.summary}\n"
        )
        metadata = {
            "source_file": f"{paper.source}_{paper.arxiv_id.replace('/', '_')}.txt",
            "source_path": paper.url or paper.pdf_url,
            "doc_type": "paper",
            "title": paper.title,
            "authors": ", ".join(paper.authors[:8]),
            "year": paper.year,
            "source": paper.source,
            "arxiv_id": paper.arxiv_id,
            "keyword": paper.keyword,
        }
        try:
            from src.rag.ingestion import IngestionManager
            manager = IngestionManager()
            result = asyncio.run(manager.add_text(text, metadata, "fpga_papers"))
            if result.success and not result.skipped:
                return result.chunks
            return 0
        except Exception:
            return 0

    @staticmethod
    def _text(node: ET.Element, path: str, ns: dict[str, str]) -> str:
        found = node.find(path, ns)
        return found.text.strip() if found is not None and found.text else ""

    @staticmethod
    def _candidate_datetime(paper: UpdateCandidate) -> datetime:
        stamp = paper.updated or paper.published
        try:
            return datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError:
            return datetime.now(timezone.utc)

    @staticmethod
    def _crossref_date(item: dict) -> str:
        for key in ("published-print", "published-online", "published", "created", "indexed"):
            parts = ((item.get(key) or {}).get("date-parts") or [])
            if parts and parts[0]:
                year = int(parts[0][0])
                month = int(parts[0][1]) if len(parts[0]) > 1 else 1
                day = int(parts[0][2]) if len(parts[0]) > 2 else 1
                return f"{year:04d}-{month:02d}-{day:02d}T00:00:00Z"
        return ""

    @staticmethod
    def _filename_for(paper: UpdateCandidate) -> str:
        safe_title = re.sub(r'[<>:"/\\|?*]', "", paper.title)
        safe_title = re.sub(r"\s+", "_", safe_title).strip("_")
        safe_title = safe_title[:90] or paper.arxiv_id.replace("/", "_")
        year = paper.year or datetime.now().strftime("%Y")
        return f"{year}_{safe_title}.pdf"

    def _load_index(self) -> list[dict]:
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def _save_index(self, index: list[dict]) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")

    def _save_report(self, report: UpdateReport) -> None:
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    def _append_history(self, report: UpdateReport) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(report.to_dict(), ensure_ascii=False) + "\n")

    @staticmethod
    def _norm_title(title: str) -> str:
        return re.sub(r"\W+", "", title.lower())

    @staticmethod
    def _content_key(paper: UpdateCandidate) -> str:
        raw = "|".join([paper.title, paper.arxiv_id, paper.url, paper.summary[:300]])
        return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def load_keywords(path: str | Path) -> list[str]:
    p = Path(path)
    if not p.exists():
        return DEFAULT_KEYWORDS
    keywords = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keywords.append(line)
    return keywords or DEFAULT_KEYWORDS
