"""Interactive query tool — search the FPGA knowledge base from the command line.

Usage:
    python scripts/query.py                 # interactive mode
    python scripts/query.py "FPGA Transformer acceleration"   # single query
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.embedding import EmbeddingModel
import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_PATH = str(PROJECT_ROOT / "data" / "chroma")


def _safe(text: str, max_len: int = 150) -> str:
    """Truncate text and replace characters that can't be printed on GBK terminals."""
    text = text[:max_len]
    try:
        text.encode("gbk")
    except UnicodeEncodeError:
        text = text.encode("gbk", errors="replace").decode("gbk")
    return text


def search(query: str, top_k: int = 5) -> None:
    model = EmbeddingModel.from_yaml()
    vec = model.encode_queries([query])
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    col = client.get_collection("fpga_papers")
    results = col.query(query_embeddings=vec.tolist(), n_results=top_k)

    print()
    print("=" * 60)
    for i, (doc_id, dist, doc_text, meta) in enumerate(
        zip(
            results["ids"][0],
            results["distances"][0],
            results["documents"][0],
            results["metadatas"][0],
        )
    ):
        source = meta.get("source_file", "?") if meta else "?"
        print(f"[{i+1}] dist={dist:.3f} | {_safe(source, 50)}")
        print(f"    {_safe(doc_text, 150)}")
        print()


def main() -> None:
    if len(sys.argv) > 1:
        search(" ".join(sys.argv[1:]))
    else:
        print("FPGA Knowledge Agent — Interactive Query")
        print("Type 'quit' or 'exit' to stop.\n")
        while True:
            try:
                query = input("Query (CN/EN): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                break
            search(query)


if __name__ == "__main__":
    main()
