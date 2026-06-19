"""Ingestion manager — hot-add and delete documents from the knowledge base.

Supports:
  - add_file(path): auto-detect type, extract, chunk, embed, store
  - add_text(text, metadata, collection): for pasted content
  - delete(source_file, collection): remove all chunks for a source file
  - stats(): per-collection chunk counts
  - list_files(collection): all ingested files in a collection
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import chromadb
    from numpy import ndarray


@dataclass
class IngestResult:
    success: bool
    file_name: str = ""
    chunks: int = 0
    skipped: bool = False
    error: str | None = None


@dataclass
class CollectionStats:
    name: str
    chunk_count: int
    file_count: int
    description: str = ""


# ── Helpers ─────────────────────────────────────────────────────

def _compute_file_hash(file_path: str) -> str:
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _detect_doc_type(file_path: str) -> str:
    """Guess doc_type from file extension."""
    ext = Path(file_path).suffix.lower()
    if ext in (".cpp", ".c", ".h", ".v", ".sv"):
        return "code"
    if ext == ".pdf":
        # Heuristic: files under docs/ are official_doc, under papers/ are paper
        fp = file_path.lower().replace("\\", "/")
        if "/docs/" in fp or "ug" in Path(file_path).stem.lower():
            return "official_doc"
        return "paper"
    if ext in (".txt", ".md"):
        return "official_doc"
    return "unknown"


def _detect_language(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    return {
        ".cpp": "hls", ".c": "hls", ".h": "hls",
        ".v": "verilog", ".sv": "verilog",
    }.get(ext, "unknown")


# ── IngestionManager ────────────────────────────────────────────


class IngestionManager:
    """Hot-add/delete documents from the ChromaDB knowledge base."""

    COLLECTIONS = {
        "paper": "fpga_papers",
        "code": "fpga_code",
        "official_doc": "fpga_docs",
    }

    def __init__(self, chroma_path: str = "data/chroma") -> None:
        self._chroma_path = chroma_path
        self._client: "chromadb.PersistentClient | None" = None
        self._embedder = None

    @property
    def client(self) -> "chromadb.PersistentClient":
        if self._client is None:
            import chromadb
            chroma = Path(self._chroma_path)
            if not chroma.is_absolute():
                chroma = Path(__file__).resolve().parent.parent.parent / chroma
            self._chroma_path = str(chroma)
            self._client = chromadb.PersistentClient(path=self._chroma_path)
        return self._client

    @property
    def embedder(self):
        if self._embedder is None:
            from src.models.embedding import EmbeddingModel
            from src.rag.embedder import Embedder
            self._embedder = Embedder(EmbeddingModel.from_yaml())
        return self._embedder

    # ── Public API ──────────────────────────────────────────────

    async def add_file(self, file_path: str, doc_type: str | None = None) -> IngestResult:
        """Add a single file to the knowledge base.

        Args:
            file_path: Path to the file (PDF, code, txt).
            doc_type: Override doc type detection. One of: paper, code, official_doc.

        Returns:
            IngestResult indicating success, chunk count, or skip reason.
        """
        fp = Path(file_path)
        if not fp.exists():
            return IngestResult(success=False, file_name=fp.name, error="File not found")
        if not fp.is_file():
            return IngestResult(success=False, file_name=fp.name, error="Not a file")

        detected = doc_type or _detect_doc_type(str(fp))
        collection_name = self.COLLECTIONS.get(detected)
        if collection_name is None:
            return IngestResult(
                success=False, file_name=fp.name,
                error=f"Unknown doc_type '{detected}'. Use: paper, code, official_doc.",
            )

        file_hash = _compute_file_hash(str(fp))

        # Check if already ingested
        col = self._get_or_create_collection(collection_name)
        existing = col.get(where={"file_hash": file_hash}, limit=1)
        if existing["ids"]:
            return IngestResult(
                success=True, file_name=fp.name, skipped=True,
                chunks=len(existing["ids"]),
            )

        # Extract text
        text = self._extract_text(str(fp))
        if not text.strip():
            return IngestResult(success=False, file_name=fp.name, error="No extractable text")

        # Build metadata
        meta = self._build_metadata(str(fp), text, detected)

        # Chunk
        chunks = self._chunk(text, detected, language=_detect_language(str(fp)))

        # Embed and store
        self._store_chunks(col, chunks, meta, file_hash)

        return IngestResult(
            success=True, file_name=fp.name, chunks=len(chunks),
        )

    async def add_text(
        self, text: str, metadata: dict, collection_name: str,
    ) -> IngestResult:
        """Add raw text content to a collection.

        Args:
            text: The text content to ingest.
            metadata: Must include at least 'source_file' and 'doc_type'.
            collection_name: Target collection (fpga_papers, fpga_code, fpga_docs).

        Returns:
            IngestResult.
        """
        if not text.strip():
            return IngestResult(success=False, error="Empty text")

        doc_type = metadata.get("doc_type", "paper")
        source = metadata.get("source_file", "user_text")

        # Dedup by content hash
        content_hash = hashlib.md5(text.encode()).hexdigest()
        col = self._get_or_create_collection(collection_name)
        existing = col.get(where={"content_hash": content_hash}, limit=1)
        if existing["ids"]:
            return IngestResult(
                success=True, file_name=source, skipped=True,
                chunks=len(existing["ids"]),
            )

        chunks = self._chunk(text, doc_type)
        meta = {**metadata, "content_hash": content_hash}
        self._store_chunks(col, chunks, meta, content_hash)

        return IngestResult(
            success=True, file_name=source, chunks=len(chunks),
        )

    async def delete(self, source_file: str, collection_name: str | None = None) -> bool:
        """Delete all chunks for a given source_file.

        If collection_name is not specified, tries all collections.
        """
        removed = False
        collections = (
            [collection_name] if collection_name
            else list(self.COLLECTIONS.values())
        )
        for cn in collections:
            try:
                col = self.client.get_collection(cn)
                results = col.get(where={"source_file": source_file})
                if results["ids"]:
                    col.delete(ids=results["ids"])
                    removed = True
            except Exception:
                pass
        return removed

    def stats(self) -> list[CollectionStats]:
        """Return stats for all collections."""
        result = []
        for cn in self.COLLECTIONS.values():
            try:
                col = self.client.get_collection(cn)
                data = col.get()
                file_count = len(set(
                    m.get("source_file", "") for m in (data["metadatas"] or [])
                ))
                desc = ""
                if col.metadata:
                    desc = col.metadata.get("description", "")
                result.append(CollectionStats(
                    name=cn,
                    chunk_count=len(data["ids"]),
                    file_count=file_count,
                    description=desc,
                ))
            except Exception:
                result.append(CollectionStats(name=cn, chunk_count=0, file_count=0))
        return result

    def list_files(self, collection_name: str) -> list[dict]:
        """List all files in a collection with their metadata."""
        try:
            col = self.client.get_collection(collection_name)
            data = col.get()
            seen: dict[str, dict] = {}
            for meta in (data["metadatas"] or []):
                src = meta.get("source_file", "unknown")
                if src not in seen:
                    seen[src] = {
                        "file": src,
                        "doc_type": meta.get("doc_type", ""),
                        "title": meta.get("title", ""),
                        "year": meta.get("year", ""),
                        "language": meta.get("language", ""),
                        "chunks": 0,
                    }
                seen[src]["chunks"] += 1
            return sorted(seen.values(), key=lambda x: x["file"])
        except Exception:
            return []

    # ── Internal ────────────────────────────────────────────────

    def _get_or_create_collection(self, name: str) -> "chromadb.Collection":
        return self.client.get_or_create_collection(name)

    def _extract_text(self, file_path: str) -> str:
        """Extract text from PDF or read code/txt files."""
        ext = Path(file_path).suffix.lower()
        if ext == ".pdf":
            try:
                import fitz
                doc = fitz.open(file_path)
                text = "\n\n".join(page.get_text() for page in doc)
                doc.close()
                return text
            except Exception:
                return ""
        else:
            try:
                return Path(file_path).read_text(encoding="utf-8", errors="replace")
            except Exception:
                return ""

    def _build_metadata(self, file_path: str, text: str, doc_type: str) -> dict:
        """Build metadata dict for a file."""
        import re
        fp = Path(file_path)
        meta = {
            "source_file": fp.name,
            "source_path": str(fp),
            "doc_type": doc_type,
            "title": "",
            "authors": "",
            "year": "",
            "language": _detect_language(file_path) if doc_type == "code" else "",
        }

        if doc_type == "paper":
            # Try PDF metadata
            if fp.suffix.lower() == ".pdf":
                try:
                    import fitz
                    doc = fitz.open(file_path)
                    pdf_meta = doc.metadata
                    doc.close()
                    if pdf_meta.get("title"):
                        meta["title"] = pdf_meta["title"].strip()
                    if pdf_meta.get("author"):
                        meta["authors"] = pdf_meta["author"].strip()
                except Exception:
                    pass

            # Text-based fallback
            if not meta["title"]:
                for line in text.strip().split("\n")[:5]:
                    clean = line.strip()
                    if 15 < len(clean) < 300:
                        meta["title"] = clean
                        break
            if not meta["authors"]:
                for i, line in enumerate(text.strip().split("\n")[:8]):
                    clean = line.strip()
                    if not clean or len(clean) < 5:
                        continue
                    if clean.lower().startswith(("abstract", "introduction", "http", "arxiv")):
                        continue
                    if 10 < len(clean) < 500 and "," in clean and i >= 1:
                        meta["authors"] = clean
                        break
            year_match = re.search(r"(19|20)\d{2}", text[:2000])
            if year_match:
                meta["year"] = year_match.group(0)

        elif doc_type == "official_doc":
            for line in text.strip().split("\n")[:5]:
                clean = line.strip()
                if 10 < len(clean) < 300:
                    meta["title"] = clean
                    break

        return meta

    def _chunk(self, text: str, doc_type: str, **kwargs) -> list:
        """Chunk text according to doc type."""
        from src.rag.chunker import chunk_document, ChunkStrategy

        if doc_type == "code":
            return chunk_document(text, ChunkStrategy.CODE, language=kwargs.get("language", "hls"))
        else:
            return chunk_document(text, ChunkStrategy.SEMANTIC, chunk_size=512, overlap=64)

    def _store_chunks(
        self, col: "chromadb.Collection", chunks: list, meta: dict, file_hash: str,
    ) -> None:
        """Embed chunks and store in ChromaDB."""
        chunk_texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_batch(chunk_texts)

        ids = []
        metadatas = []
        for c in chunks:
            chunk_id = f"{meta.get('doc_type', 'doc')}_{file_hash}_{c.chunk_index}"
            ids.append(chunk_id)
            metadatas.append({**meta, "chunk_index": c.chunk_index, "file_hash": file_hash})

        col.add(
            ids=ids,
            embeddings=embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings,
            documents=chunk_texts,
            metadatas=metadatas,
        )
