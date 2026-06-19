"""PDF loader with page-level text preservation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class LoadedPage:
    page: int
    text: str


@dataclass
class LoadedDocument:
    path: str
    title: str
    pages: list[LoadedPage]
    metadata: dict

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)


def load_pdf(path: str | Path) -> LoadedDocument:
    p = Path(path)
    pages: list[LoadedPage] = []
    metadata: dict = {}
    try:
        import fitz

        doc = fitz.open(str(p))
        metadata = dict(doc.metadata or {})
        for idx, page in enumerate(doc, start=1):
            pages.append(LoadedPage(page=idx, text=page.get_text() or ""))
        doc.close()
    except Exception:
        try:
            from PyPDF2 import PdfReader

            reader = PdfReader(str(p))
            metadata = {k: str(v) for k, v in (reader.metadata or {}).items()}
            for idx, page in enumerate(reader.pages, start=1):
                pages.append(LoadedPage(page=idx, text=page.extract_text() or ""))
        except Exception:
            pages = []
    title = str(metadata.get("title") or metadata.get("/Title") or p.stem)
    return LoadedDocument(path=str(p), title=title.strip(), pages=pages, metadata=metadata)

