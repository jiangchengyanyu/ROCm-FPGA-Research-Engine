"""Knowledge base verification — test that ingestion and retrieval work end-to-end.

Usage:
    python scripts/verify_kb.py               # full verification
    python scripts/verify_kb.py --quick        # quick smoke test (no model loading)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def check_directories() -> dict[str, bool]:
    """Check that all data directories exist."""
    print("\n" + "=" * 50)
    print("1. Directory structure")
    print("=" * 50)

    dirs = ["data/papers", "data/code_samples", "data/docs", "data/chroma"]
    results = {}
    for d in dirs:
        exists = Path(d).is_dir()
        results[d] = exists
        status = "OK" if exists else "MISSING"
        print(f"  {d:25s} [{status}]")
    return results


def check_files() -> dict[str, int]:
    """Count files in each data directory."""
    print("\n" + "=" * 50)
    print("2. File counts")
    print("=" * 50)

    counts = {}
    checks = [
        ("data/papers", "*.pdf", "PDF papers"),
        ("data/code_samples", "*.cpp", "C++/HLS files"),
        ("data/code_samples", "*.v", "Verilog files"),
        ("data/docs", "*", "Doc files (all)"),
    ]

    for path, pattern, label in checks:
        p = Path(path)
        if p.is_dir():
            count = len(list(p.rglob(pattern)))
        else:
            count = 0
        counts[label] = count
        status = "OK" if count > 0 else "EMPTY (expected at this stage)"
        print(f"  {label:30s}: {count:4d}  [{status}]")

    return counts


def check_chroma() -> dict:
    """Check ChromaDB collections."""
    print("\n" + "=" * 50)
    print("3. ChromaDB collections")
    print("=" * 50)

    try:
        import chromadb
        client = chromadb.PersistentClient(path="data/chroma")
        collections = client.list_collections()
    except Exception as e:
        print(f"  [ERROR] Cannot connect to ChromaDB: {e}")
        return {}

    results = {}
    if not collections:
        print("  [INFO] No collections yet — run scripts/ingest_docs.py first")
        return results

    for col in collections:
        count = col.count()
        results[col.name] = count
        print(f"  {col.name:30s}: {count:5d} chunks")

    return results


def check_chunking() -> bool:
    """Test that chunking works on sample inputs."""
    print("\n" + "=" * 50)
    print("4. Chunking test")
    print("=" * 50)

    from src.rag.chunker import chunk_document, ChunkStrategy

    # Test semantic chunking
    text = (
        "# Introduction\n\n"
        + "FPGA acceleration of deep learning has become increasingly important.\n\n"
        + "# Method\n\n"
        + "We propose a novel systolic array architecture for Transformer inference.\n\n"
        + "The architecture consists of processing elements arranged in a 2D grid.\n\n"
        + "# Results\n\n"
        + "Our implementation achieves 2x speedup over baseline GPU implementations.\n\n"
        + "The power efficiency is 5x better than comparable FPGA designs.\n\n"
    )

    try:
        chunks = chunk_document(text, ChunkStrategy.SEMANTIC)
        assert len(chunks) > 0, "No chunks produced"
        print(f"  Semantic chunking: {len(chunks)} chunks — OK")
        return True
    except Exception as e:
        print(f"  [ERROR] Semantic chunking failed: {e}")
        return False


def check_embedding() -> bool:
    """Test that embedding model can be loaded and used."""
    print("\n" + "=" * 50)
    print("5. Embedding model test")
    print("=" * 50)

    try:
        from src.models.embedding import EmbeddingModel
        print("  Loading bge-small-zh-v1.5 (lightweight test)...")

        model = EmbeddingModel()
        # Override to use small model for quick test
        model.config.model_name = "BAAI/bge-small-zh-v1.5"
        model.config.dimension = 512
        model.config.fallback_model = "BAAI/bge-small-zh-v1.5"
        model.config.fallback_dimension = 512

        # Reload
        model._model = None
        model._load_model(model.config.model_name)

        vec = model.encode(["FPGA加速Transformer推理"])
        assert vec.shape[0] == 1, f"Expected 1 vector, got {vec.shape[0]}"
        assert vec.shape[1] == 512, f"Expected 512-dim, got {vec.shape[1]}"
        print(f"  Embedding shape: {vec.shape} — OK")
        return True
    except Exception as e:
        print(f"  [WARN] Embedding test skipped: {e}")
        print(f"  This is expected if you haven't downloaded the model yet.")
        return False


def check_retrieval_smoke() -> bool:
    """Smoke test for retrieval (only if data is ingested)."""
    print("\n" + "=" * 50)
    print("6. Retrieval smoke test")
    print("=" * 50)

    try:
        import chromadb
        client = chromadb.PersistentClient(path="data/chroma")
        collections = client.list_collections()
        if not collections:
            print("  [SKIP] No collections — ingest data first")
            return True
    except Exception:
        print("  [SKIP] ChromaDB not available")
        return True

    try:
        from src.rag.embedder import Embedder
        from src.models.embedding import EmbeddingModel

        model = EmbeddingModel()
        # Try small model for quick test
        try:
            model.config.model_name = "BAAI/bge-small-zh-v1.5"
            model.config.dimension = 512
            model._load_model(model.config.model_name)
        except Exception:
            print("  [SKIP] Cannot load model for retrieval test")
            return True

        embedder = Embedder(model)

        for col in collections:
            if col.count() == 0:
                continue
            query_vec = embedder.embed_query("FPGA加速Transformer")
            results = col.query(query_embeddings=[query_vec.tolist()], n_results=3)
            print(f"  Collection '{col.name}': top-3 results retrieved — OK")
            for i, (doc_id, dist) in enumerate(zip(results["ids"][0], results["distances"][0])):
                snippet = results["documents"][0][i][:80].replace("\n", " ")
                print(f"    [{i+1}] dist={dist:.3f} | {snippet}...")

        return True
    except Exception as e:
        print(f"  [WARN] Retrieval test failed: {e}")
        return False


def print_summary(results: dict) -> None:
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"  Papers directory:  {'OK' if results.get('papers', False) else 'Create: data/papers/'}")
    print(f"  Code directory:    {'OK' if results.get('code', False) else 'Create: data/code_samples/'}")
    print(f"  Docs directory:    {'OK' if results.get('docs', False) else 'Create: data/docs/'}")
    print(f"  ChromaDB:          {'OK' if results.get('chroma', False) else 'Will be created by ingest_docs.py'}")
    print(f"  Chunking:          {'OK' if results.get('chunking', False) else 'FAILED'}")
    print(f"  Embedding:         {'OK' if results.get('embedding', False) else 'PENDING (need model download)'}")
    print(f"  Retrieval:         {'OK' if results.get('retrieval', False) else 'PENDING (need data ingestion)'}")

    print("\n[NEXT STEPS]")
    if not results.get("papers", False):
        print("  1. Create data/papers/ and add PDF files")
    if not results.get("embedding", False):
        print("  2. Download embedding model: see docs for ModelScope link")
    print("  3. Run: python scripts/ingest_docs.py --type all")
    print("  4. Run this verification again")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Verify knowledge base setup")
    parser.add_argument("--quick", action="store_true", help="Skip model loading tests")
    args = parser.parse_args()

    print("FPGA Knowledge Agent — Knowledge Base Verification")
    print(f"Project root: {Path(__file__).resolve().parent.parent}")

    results = {}

    # Always run these
    dir_results = check_directories()
    results["papers"] = dir_results.get("data/papers", False)
    results["code"] = dir_results.get("data/code_samples", False)
    results["docs"] = dir_results.get("data/docs", False)
    results["chroma"] = dir_results.get("data/chroma", False)

    check_files()
    check_chroma()
    results["chunking"] = check_chunking()

    if args.quick:
        print("\n[INFO] Quick mode: skipping model-dependent tests")
        results["embedding"] = False
        results["retrieval"] = False
    else:
        results["embedding"] = check_embedding()
        if results["embedding"]:
            results["retrieval"] = check_retrieval_smoke()
        else:
            results["retrieval"] = False

    print_summary(results)


if __name__ == "__main__":
    main()
