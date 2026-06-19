"""Code file loader."""

from __future__ import annotations

from pathlib import Path

from src.kb_ingest.detect_type import language_from_path
from src.kb_ingest.loaders.pdf_loader import LoadedDocument, LoadedPage


def load_code(path: str | Path) -> LoadedDocument:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    return LoadedDocument(
        path=str(p),
        title=p.name,
        pages=[LoadedPage(page=1, text=text)],
        metadata={"language": language_from_path(p)},
    )

