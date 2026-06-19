"""Batch document ingestion — process papers, code, and docs into the vector store.

Usage:
    python scripts/ingest_docs.py --type papers              # ingest papers only
    python scripts/ingest_docs.py --type all --reset          # clear and re-ingest everything
    python scripts/ingest_docs.py --type papers --dry-run     # preview without writing
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ── Helpers ─────────────────────────────────────────────────────

def compute_file_hash(file_path: str) -> str:
    """MD5 hash of file contents for incremental ingestion tracking."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_ingestion_log(log_path: str) -> dict[str, str]:
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_ingestion_log(log_path: str, log: dict[str, str]) -> None:
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a PDF using PyMuPDF. Returns empty string on failure."""
    try:
        import fitz
    except ImportError:
        print("\n    [WARN] PyMuPDF not installed. Run: pip install pymupdf")
        return ""

    try:
        doc = fitz.open(pdf_path)
        text_parts = [page.get_text() for page in doc]
        doc.close()
        return "\n\n".join(text_parts)
    except Exception as e:
        print(f"\n    [WARN] Failed to read PDF: {e}")
        return ""


def extract_paper_metadata(pdf_path: str, text: str) -> dict:
    """Extract title/authors/year from PDF metadata, with text-based fallback."""
    import re

    meta = {
        "source_file": Path(pdf_path).name,
        "source_path": str(pdf_path),
        "doc_type": "paper",
        "title": "",
        "authors": "",
        "year": "",
    }

    # Try PDF metadata first
    try:
        import fitz
        doc = fitz.open(pdf_path)
        pdf_meta = doc.metadata
        doc.close()
        if pdf_meta.get("title"):
            meta["title"] = pdf_meta["title"].strip()
        if pdf_meta.get("author"):
            meta["authors"] = pdf_meta["author"].strip()
    except Exception:
        pass

    # Fallback: first meaningful line as title (ArXiv convention)
    if not meta["title"]:
        for line in text.strip().split("\n")[:5]:
            clean = line.strip()
            if 15 < len(clean) < 300:
                meta["title"] = clean
                break

    # Fallback: extract authors from text (usually lines 2-5 after title)
    if not meta["authors"]:
        # ArXiv convention: author line is right after title, contains commas/affiliations
        for i, line in enumerate(text.strip().split("\n")[:8]):
            clean = line.strip()
            # Skip empty, title-like, abstract-like, and section headers
            if not clean or len(clean) < 5:
                continue
            if clean.lower().startswith(("abstract", "introduction", "http", "arxiv")):
                continue
            # Author line: contains commas, has reasonable length, appears early
            if 10 < len(clean) < 500 and "," in clean and i >= 1:
                meta["authors"] = clean
                break

    # Year from first 2000 chars
    year_match = re.search(r"(19|20)\d{2}", text[:2000])
    if year_match:
        meta["year"] = year_match.group(0)

    return meta


def detect_language(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    return {".cpp": "hls", ".c": "hls", ".h": "hls",
            ".v": "verilog", ".sv": "verilog"}.get(ext, "unknown")


# ── Paper ingestion ────────────────────────────────────────────

def ingest_papers(papers_dir: str, reset: bool = False, dry_run: bool = False) -> int:
    from src.rag.chunker import chunk_document, ChunkStrategy
    from src.rag.embedder import Embedder
    from src.models.embedding import EmbeddingModel
    import chromadb

    papers_path = Path(papers_dir)
    if not papers_path.exists():
        print(f"[ERROR] Directory not found: {papers_dir}")
        return 0

    pdf_files = list(papers_path.glob("*.pdf"))
    if not pdf_files:
        print(f"[WARN] No PDF files in {papers_dir}")
        return 0

    print(f"[INFO] Found {len(pdf_files)} PDF files")

    chroma_path = str(Path(papers_dir).parent / "chroma")
    client = chromadb.PersistentClient(path=chroma_path)

    if reset:
        try:
            client.delete_collection("fpga_papers")
            print("[INFO] Reset: deleted existing 'fpga_papers' collection")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name="fpga_papers",
        metadata={"description": "FPGA acceleration research papers"}
    )

    log_path = str(Path(chroma_path) / "ingestion_log.json")
    ingestion_log = load_ingestion_log(log_path)

    print("[INFO] Loading embedding model from config/settings.yaml...")
    embedding_model = EmbeddingModel.from_yaml()
    embedder = Embedder(embedding_model)

    total_chunks, new_files, skipped = 0, 0, 0

    for i, pdf_path in enumerate(pdf_files, 1):
        file_hash = compute_file_hash(str(pdf_path))

        if file_hash in ingestion_log and not reset:
            skipped += 1
            print(f"  [{i:3d}/{len(pdf_files)}] {pdf_path.name[:60]} — SKIP (already ingested)")
            continue

        print(f"  [{i:3d}/{len(pdf_files)}] {pdf_path.name[:60]} ...", end=" ", flush=True)

        text = extract_text_from_pdf(str(pdf_path))
        if not text.strip():
            print("SKIP (no extractable text)")
            continue

        meta = extract_paper_metadata(str(pdf_path), text)
        chunks = chunk_document(text, ChunkStrategy.SEMANTIC)

        if dry_run:
            print(f"DRY-RUN: would create {len(chunks)} chunks")
            continue

        chunk_texts = [c.text for c in chunks]
        embeddings = embedder.embed_batch(chunk_texts)

        ids = [f"paper_{file_hash}_{c.chunk_index}" for c in chunks]
        metadatas = [{**meta, "chunk_index": c.chunk_index} for c in chunks]

        collection.add(
            ids=ids,
            embeddings=embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings,
            documents=chunk_texts,
            metadatas=metadatas,
        )

        ingestion_log[file_hash] = str(len(chunks))
        total_chunks += len(chunks)
        new_files += 1
        print(f"{len(chunks)} chunks | {meta.get('title', '?')[:40]}")

    if not dry_run:
        save_ingestion_log(log_path, ingestion_log)

    print(f"\n[DONE] Papers: {new_files} new → {total_chunks} chunks ({skipped} skipped)")
    return total_chunks


# ── Code ingestion ─────────────────────────────────────────────

def ingest_code(code_dir: str, reset: bool = False, dry_run: bool = False) -> int:
    from src.rag.chunker import chunk_document, ChunkStrategy
    from src.rag.embedder import Embedder
    from src.models.embedding import EmbeddingModel
    import chromadb

    code_path = Path(code_dir)
    if not code_path.exists():
        print(f"[ERROR] Directory not found: {code_dir}")
        return 0

    code_files = []
    for ext in ["*.cpp", "*.c", "*.h", "*.v", "*.sv"]:
        code_files.extend(code_path.rglob(ext))
    if not code_files:
        print(f"[WARN] No code files in {code_dir}")
        return 0

    print(f"[INFO] Found {len(code_files)} code files")

    chroma_path = str(Path(code_dir).parent / "chroma")
    client = chromadb.PersistentClient(path=chroma_path)

    if reset:
        try:
            client.delete_collection("fpga_code")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name="fpga_code",
        metadata={"description": "FPGA HLS/Verilog code samples"}
    )

    print("[INFO] Loading embedding model from config/settings.yaml...")
    embedding_model = EmbeddingModel.from_yaml()
    embedder = Embedder(embedding_model)

    total_chunks = 0

    for i, file_path in enumerate(code_files, 1):
        print(f"  [{i:3d}/{len(code_files)}] {file_path.name[:60]} ...", end=" ", flush=True)

        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                code_text = f.read()
        except Exception:
            print("SKIP (cannot read)")
            continue

        if not code_text.strip():
            print("SKIP (empty)")
            continue

        language = detect_language(str(file_path))
        chunks = chunk_document(code_text, ChunkStrategy.CODE)
        if not chunks:
            chunks = chunk_document(code_text, ChunkStrategy.FIXED_SIZE, chunk_size=1024)

        if dry_run:
            print(f"DRY-RUN: would create {len(chunks)} chunks")
            continue

        meta = {
            "source_file": file_path.name,
            "source_path": str(file_path),
            "doc_type": "code",
            "language": language,
        }

        chunk_texts = [c.text for c in chunks]
        embeddings = embedder.embed_batch(chunk_texts)
        file_hash = compute_file_hash(str(file_path))

        collection.add(
            ids=[f"code_{file_hash}_{c.chunk_index}" for c in chunks],
            embeddings=embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings,
            documents=chunk_texts,
            metadatas=[{**meta, "chunk_index": c.chunk_index} for c in chunks],
        )

        total_chunks += len(chunks)
        print(f"{len(chunks)} chunks")

    print(f"\n[DONE] Code: {len(code_files)} files → {total_chunks} chunks")
    return total_chunks


# ── Document ingestion ─────────────────────────────────────────

def ingest_docs(docs_dir: str, reset: bool = False, dry_run: bool = False) -> int:
    from src.rag.chunker import chunk_document, ChunkStrategy
    from src.rag.embedder import Embedder
    from src.models.embedding import EmbeddingModel
    import chromadb

    docs_path = Path(docs_dir)
    if not docs_path.exists():
        print(f"[ERROR] Directory not found: {docs_dir}")
        return 0

    all_files = list(docs_path.rglob("*.pdf")) + list(docs_path.rglob("*.txt"))
    if not all_files:
        print(f"[WARN] No PDF/TXT files in {docs_dir}")
        return 0

    print(f"[INFO] Found {len(all_files)} document files")

    chroma_path = str(Path(docs_dir).parent / "chroma")
    client = chromadb.PersistentClient(path=chroma_path)

    if reset:
        try:
            client.delete_collection("fpga_docs")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name="fpga_docs",
        metadata={"description": "AMD/Xilinx official documentation"}
    )

    print("[INFO] Loading embedding model from config/settings.yaml...")
    embedding_model = EmbeddingModel.from_yaml()
    embedder = Embedder(embedding_model)

    total_chunks = 0

    for i, file_path in enumerate(all_files, 1):
        print(f"  [{i:3d}/{len(all_files)}] {file_path.name[:60]} ...", end=" ", flush=True)

        if file_path.suffix.lower() == ".pdf":
            text = extract_text_from_pdf(str(file_path))
        else:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()
            except Exception:
                print("SKIP")
                continue

        if not text.strip():
            print("SKIP (no text)")
            continue

        chunks = chunk_document(text, ChunkStrategy.SEMANTIC, chunk_size=512, overlap=128)

        if dry_run:
            print(f"DRY-RUN: would create {len(chunks)} chunks")
            continue

        meta = {
            "source_file": file_path.name,
            "source_path": str(file_path),
            "doc_type": "official_doc",
        }

        chunk_texts = [c.text for c in chunks]
        embeddings = embedder.embed_batch(chunk_texts)
        file_hash = compute_file_hash(str(file_path))

        collection.add(
            ids=[f"doc_{file_hash}_{c.chunk_index}" for c in chunks],
            embeddings=embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings,
            documents=chunk_texts,
            metadatas=[{**meta, "chunk_index": c.chunk_index} for c in chunks],
        )

        total_chunks += len(chunks)
        print(f"{len(chunks)} chunks")

    print(f"\n[DONE] Docs: {len(all_files)} files → {total_chunks} chunks")
    return total_chunks


# ── Main ────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest documents into the FPGA Knowledge Agent vector database"
    )
    parser.add_argument("--papers-dir", default="data/papers")
    parser.add_argument("--code-dir", default="data/code_samples")
    parser.add_argument("--docs-dir", default="data/docs")
    parser.add_argument("--type", choices=["papers", "code", "docs", "all"], default="all")
    parser.add_argument("--reset", action="store_true",
                        help="Clear existing collection before ingestion")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview without actually writing to the database")
    args = parser.parse_args()

    start = datetime.now()
    total = 0

    if args.type in ("papers", "all"):
        total += ingest_papers(args.papers_dir, reset=args.reset, dry_run=args.dry_run)
    if args.type in ("code", "all"):
        total += ingest_code(args.code_dir, reset=args.reset, dry_run=args.dry_run)
    if args.type in ("docs", "all"):
        total += ingest_docs(args.docs_dir, reset=args.reset, dry_run=args.dry_run)

    elapsed = (datetime.now() - start).total_seconds()
    print(f"\n{'='*50}")
    print(f"Total: {total} chunks ingested in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
