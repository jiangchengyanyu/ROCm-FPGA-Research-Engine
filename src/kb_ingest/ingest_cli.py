"""CLI for multi-type FPGA/HLS knowledge ingestion."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from src.kb_ingest.chunkers.code_chunker import chunk_code
from src.kb_ingest.chunkers.error_chunker import chunk_error_pattern
from src.kb_ingest.chunkers.manual_chunker import chunk_manual
from src.kb_ingest.chunkers.paper_chunker import chunk_paper
from src.kb_ingest.chunkers.rocm_doc_chunker import chunk_rocm_doc
from src.kb_ingest.detect_type import CODE_EXTS, detect_doc_type
from src.kb_ingest.enrichers.hls_rule_extractor import extract_hls_rules
from src.kb_ingest.enrichers.metadata_enricher import title_from_text, year_from_text_or_name
from src.kb_ingest.indexes.bm25_index import build_bm25_index
from src.kb_ingest.indexes.code_index import build_code_index
from src.kb_ingest.indexes.error_index import build_error_index
from src.kb_ingest.loaders.code_loader import load_code
from src.kb_ingest.loaders.error_pattern_loader import load_error_patterns
from src.kb_ingest.loaders.markdown_loader import load_markdown
from src.kb_ingest.loaders.pdf_loader import LoadedDocument, load_pdf
from src.kb_ingest.manifest import read_jsonl, write_jsonl, write_manifest
from src.kb_ingest.schemas import (
    ChunkRecord,
    CodeUnitRecord,
    DocumentRecord,
    ErrorPatternRecord,
    HLSRuleRecord,
    IngestedCorpus,
    PaperCardRecord,
    file_sha1,
    stable_id,
)


SUPPORTED_EXTS = {".pdf", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml"} | CODE_EXTS
SKIP_DIRS = {"benchmark", "chroma", "processed", "indexes", "__pycache__"}
SKIP_FILES = {"sessions.json", "ui_server.err.log", "ui_server.out.log", "papers_index.json"}


def _iter_files(input_path: str | Path, doc_type: str | None = None) -> list[Path]:
    root = Path(input_path)
    if not root.exists():
        return []
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED_EXTS else []
    files = []
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTS:
            continue
        rel_parts = {part.lower() for part in p.relative_to(root).parts[:-1]}
        if rel_parts & SKIP_DIRS or p.name in SKIP_FILES:
            continue
        files.append(p)
    if doc_type:
        files = [p for p in files if detect_doc_type(p, None) == doc_type or doc_type == "all"]
    return sorted(files)


def _document_record(path: Path, doc_type: str, loaded: LoadedDocument | None = None) -> DocumentRecord:
    text = loaded.text if loaded else ""
    title = loaded.title if loaded else title_from_text(text, path.stem)
    return DocumentRecord(
        doc_id=stable_id("doc", path, file_sha1(path)),
        source_path=str(path),
        doc_type=doc_type,
        title=title,
        source_name=path.name,
        version=None,
        year=year_from_text_or_name(text, path) if text else None,
        authors=[],
        official=doc_type in {"manual", "rocm_doc"},
        license=None,
        hash=file_sha1(path),
    )


def _load_by_type(path: Path, doc_type: str) -> LoadedDocument:
    if doc_type in {"manual", "paper"} and path.suffix.lower() == ".pdf":
        return load_pdf(path)
    if doc_type == "code":
        return load_code(path)
    return load_markdown(path)


def ingest_file(path: Path, doc_type: str | None = None) -> IngestedCorpus:
    detected = detect_doc_type(path, doc_type)
    corpus = IngestedCorpus()
    if detected == "error_pattern":
        patterns = load_error_patterns(path)
        doc = DocumentRecord(
            doc_id=stable_id("doc", path, file_sha1(path)),
            source_path=str(path),
            doc_type="error_pattern",
            title=path.stem,
            source_name=path.name,
            official=False,
            hash=file_sha1(path),
        )
        corpus.documents.append(doc)
        corpus.error_patterns.extend(patterns)
        corpus.chunks.extend(chunk_error_pattern(record, doc.doc_id) for record in patterns)
        return corpus

    loaded = _load_by_type(path, detected)
    if not loaded.text.strip():
        return corpus
    doc = _document_record(path, detected, loaded)
    corpus.documents.append(doc)
    if detected == "manual":
        chunks = chunk_manual(loaded, doc.doc_id)
        corpus.chunks.extend(chunks)
        corpus.hls_rules.extend(extract_hls_rules(chunks))
    elif detected == "paper":
        chunks, card = chunk_paper(loaded, doc.doc_id)
        corpus.chunks.extend(chunks)
        corpus.paper_cards.append(card)
    elif detected == "code":
        chunks, units = chunk_code(loaded, doc.doc_id)
        corpus.chunks.extend(chunks)
        corpus.code_units.extend(units)
    elif detected == "rocm_doc":
        corpus.chunks.extend(chunk_rocm_doc(loaded, doc.doc_id))
    else:
        # Generic markdown is useful but lower-confidence.
        generic = LoadedDocument(path=loaded.path, title=loaded.title, pages=loaded.pages, metadata=loaded.metadata)
        chunks = chunk_rocm_doc(generic, doc.doc_id) if "rocm" in str(path).lower() else chunk_manual(generic, doc.doc_id)
        for chunk in chunks:
            chunk.doc_type = "markdown"
            chunk.evidence_level = "general"
        corpus.chunks.extend(chunks)
    return corpus


def merge_corpus(items: list[IngestedCorpus]) -> IngestedCorpus:
    merged = IngestedCorpus()
    for item in items:
        merged.documents.extend(item.documents)
        merged.chunks.extend(item.chunks)
        merged.code_units.extend(item.code_units)
        merged.hls_rules.extend(item.hls_rules)
        merged.paper_cards.extend(item.paper_cards)
        merged.error_patterns.extend(item.error_patterns)
    # Built-in errors are always included as local repair knowledge.
    builtin_doc_id = stable_id("doc", "builtin_error_patterns")
    existing_errors = {e.error_id for e in merged.error_patterns}
    builtin_patterns = [p for p in load_error_patterns(None) if p.error_id not in existing_errors]
    if builtin_patterns:
        merged.documents.append(DocumentRecord(
            doc_id=builtin_doc_id,
            source_path="builtin:hls_error_patterns",
            doc_type="error_pattern",
            title="Built-in HLS error patterns",
            source_name="builtin",
            official=False,
            hash=stable_id("hash", "builtin_error_patterns"),
        ))
        merged.error_patterns.extend(builtin_patterns)
        merged.chunks.extend(chunk_error_pattern(record, builtin_doc_id) for record in builtin_patterns)
    return merged


def load_existing_corpus(output_dir: str | Path) -> IngestedCorpus:
    out = Path(output_dir)
    return IngestedCorpus(
        documents=[DocumentRecord(**row) for row in read_jsonl(out / "documents.jsonl")],
        chunks=[ChunkRecord(**row) for row in read_jsonl(out / "chunks.jsonl")],
        code_units=[CodeUnitRecord(**row) for row in read_jsonl(out / "code_units.jsonl")],
        hls_rules=[HLSRuleRecord(**row) for row in read_jsonl(out / "hls_rules.jsonl")],
        paper_cards=[PaperCardRecord(**row) for row in read_jsonl(out / "paper_cards.jsonl")],
        error_patterns=[ErrorPatternRecord(**row) for row in read_jsonl(out / "error_patterns.jsonl")],
    )


def merge_existing_corpus(existing: IngestedCorpus, incoming: IngestedCorpus) -> IngestedCorpus:
    """Merge processed corpora using stable IDs and file hashes.

    If a source file has the same path and hash, it is skipped. If the path is
    the same but the hash changed, the old records for that doc_id are removed
    before adding the new version.
    """
    existing_by_path = {doc.source_path: doc for doc in existing.documents}
    changed_doc_ids: set[str] = set()
    incoming_docs: list[DocumentRecord] = []

    for doc in incoming.documents:
        old = existing_by_path.get(doc.source_path)
        if old and old.hash == doc.hash:
            continue
        if old and old.hash != doc.hash:
            changed_doc_ids.add(old.doc_id)
        incoming_docs.append(doc)

    incoming_doc_ids = {doc.doc_id for doc in incoming_docs}

    merged = IngestedCorpus(
        documents=[
            doc for doc in existing.documents
            if doc.doc_id not in changed_doc_ids and doc.doc_id not in incoming_doc_ids
        ],
        chunks=[
            row for row in existing.chunks
            if row.doc_id not in changed_doc_ids and row.doc_id not in incoming_doc_ids
        ],
        code_units=[
            row for row in existing.code_units
            if row.doc_id not in changed_doc_ids and row.doc_id not in incoming_doc_ids
        ],
        hls_rules=[
            row for row in existing.hls_rules
            if row.source_chunk_id not in {c.chunk_id for c in existing.chunks if c.doc_id in changed_doc_ids}
        ],
        paper_cards=[
            row for row in existing.paper_cards
            if row.paper_id not in changed_doc_ids and row.paper_id not in incoming_doc_ids
        ],
        error_patterns=list(existing.error_patterns),
    )

    existing_error_ids = {row.error_id for row in merged.error_patterns}
    merged.documents.extend(incoming_docs)
    merged.chunks.extend([row for row in incoming.chunks if row.doc_id in incoming_doc_ids])
    merged.code_units.extend([row for row in incoming.code_units if row.doc_id in incoming_doc_ids])
    merged.hls_rules.extend([
        row for row in incoming.hls_rules
        if row.source_chunk_id in {c.chunk_id for c in incoming.chunks if c.doc_id in incoming_doc_ids}
    ])
    merged.paper_cards.extend([row for row in incoming.paper_cards if row.paper_id in incoming_doc_ids])
    merged.error_patterns.extend([row for row in incoming.error_patterns if row.error_id not in existing_error_ids])

    return merge_corpus([merged])


def write_outputs(corpus: IngestedCorpus, output_dir: str | Path, build_indexes: bool = False) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = {
        "documents": write_jsonl(out / "documents.jsonl", corpus.documents),
        "chunks": write_jsonl(out / "chunks.jsonl", corpus.chunks),
        "code_units": write_jsonl(out / "code_units.jsonl", corpus.code_units),
        "hls_rules": write_jsonl(out / "hls_rules.jsonl", corpus.hls_rules),
        "paper_cards": write_jsonl(out / "paper_cards.jsonl", corpus.paper_cards),
        "error_patterns": write_jsonl(out / "error_patterns.jsonl", corpus.error_patterns),
    }
    index_paths = {
        "bm25": str(out / "indexes" / "bm25"),
        "code": str(out / "indexes" / "code_symbols"),
        "error": str(out / "indexes" / "error_patterns"),
    }
    if build_indexes:
        build_bm25_index([c.to_dict() for c in corpus.chunks], out / "indexes" / "bm25")
        build_code_index([u.to_dict() for u in corpus.code_units], out / "indexes" / "code_symbols")
        build_error_index([e.to_dict() for e in corpus.error_patterns], out / "indexes" / "error_patterns")
    manifest = {
        "source_files": [
            {
                "path": doc.source_path,
                "doc_type": doc.doc_type,
                "hash": doc.hash,
                "status": "ok",
            }
            for doc in corpus.documents
        ],
        "counts": counts,
        "chunking_config": {
            "manual": "heading/page-aware chunks with official_rule/example evidence levels",
            "paper": "section-aware chunks plus PaperCardRecord",
            "code": "symbol/function chunks plus CodeUnitRecord",
            "error_pattern": "one repair case per ErrorPatternRecord",
            "rocm_doc": "command-block aware chunks",
        },
        "embedding_model": "not built in local P1; use existing Chroma path or ROCm build step",
        "bm25_config": "simple JSON lexical index",
        "index_paths": index_paths,
    }
    write_manifest(out / "manifest.json", manifest)
    return {"counts": counts, "index_paths": index_paths}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed FPGA/HLS knowledge corpus.")
    parser.add_argument("--input", default="data", help="Input file or directory.")
    parser.add_argument("--output", default="data/processed", help="Processed output directory.")
    parser.add_argument("--doc-type", default=None, choices=["manual", "paper", "code", "error_pattern", "rocm_doc", "markdown", "all"])
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--merge-existing", action="store_true", help="Append/update files into an existing processed corpus.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--build-dense-index", action="store_true")
    parser.add_argument("--build-bm25-index", action="store_true")
    parser.add_argument("--build-code-index", action="store_true")
    parser.add_argument("--build-error-index", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if args.reset and args.merge_existing:
        raise ValueError("--reset and --merge-existing cannot be used together")
    if args.reset and output.exists() and not args.dry_run:
        shutil.rmtree(output)

    doc_type = None if args.doc_type == "all" else args.doc_type
    files = _iter_files(args.input, doc_type=doc_type)
    if args.dry_run:
        preview = [{"path": str(p), "doc_type": detect_doc_type(p, doc_type)} for p in files[:200]]
        print(json.dumps({"count": len(files), "preview": preview}, ensure_ascii=False, indent=2))
        return

    corpora = [ingest_file(path, doc_type=doc_type) for path in files]
    corpus = merge_corpus(corpora)
    if args.merge_existing:
        corpus = merge_existing_corpus(load_existing_corpus(output), corpus)
    build_indexes = args.build_index or args.build_bm25_index or args.build_code_index or args.build_error_index
    result = write_outputs(corpus, output, build_indexes=build_indexes)
    print(json.dumps({"input": args.input, "output": args.output, **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
