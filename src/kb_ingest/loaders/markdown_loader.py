"""Markdown/text loader."""

from __future__ import annotations

from pathlib import Path

from src.kb_ingest.loaders.pdf_loader import LoadedDocument, LoadedPage


def load_markdown(path: str | Path) -> LoadedDocument:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    title = p.stem
    for line in text.splitlines()[:20]:
        clean = line.strip().lstrip("#").strip()
        if clean:
            title = clean[:160]
            break
    return LoadedDocument(path=str(p), title=title, pages=[LoadedPage(page=1, text=text)], metadata={})

