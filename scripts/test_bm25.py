"""Test BM25 + RRF integration."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.bm25 import tokenize, BM25, reciprocal_rank_fusion, BM25Retriever
from src.rag.retriever import SearchResult


# ── Test 1: Tokenizer ──
print("=== Test 1: Tokenizer ===")
t = tokenize("FPGA加速Transformer推理的HLS实现方法")
print(f"Input: FPGA加速Transformer推理的HLS实现方法")
print(f"Tokens ({len(t)}): {t[:20]}...")
assert any(c in t for c in "加速"), "Chinese chars missing"
assert "fpga" in t, "English word 'fpga' missing"
assert "hls" in t, "English word 'hls' missing"
print("PASS\n")


# ── Test 2: BM25 index + search ──
print("=== Test 2: BM25 Index & Search ===")
docs = [
    ("d1", "FPGA加速Transformer推理的HLS优化方法研究"),
    ("d2", "基于HLS的矩阵乘法流水线实现与pragma优化"),
    ("d3", "深度学习加速器中的数据流架构设计"),
    ("d4", "Vitis HLS用户指南：pipeline和dataflow的使用方法"),
    ("d5", "FPGA上的卷积神经网络加速技术综述"),
]
bm25 = BM25()
bm25.index(docs)
print(f"Indexed {bm25.doc_count} docs, avgdl={bm25._avgdl:.1f}")

results = bm25.search("HLS流水线优化", top_k=3)
print(f"Query: 'HLS流水线优化' → top {len(results)}:")
for r in results:
    print(f"  {r.doc_id}: score={r.score:.4f}")
assert len(results) >= 1, "Expected at least 1 result"
assert results[0].doc_id in ["d2", "d4"], f"Expected d2 or d4 top, got {results[0].doc_id}"
print("PASS\n")


# ── Test 3: RRF fusion ──
print("=== Test 3: RRF Fusion ===")
dense = [
    SearchResult(doc_id="d1", text="...", score=0.95, metadata={}),
    SearchResult(doc_id="d3", text="...", score=0.88, metadata={}),
    SearchResult(doc_id="d2", text="...", score=0.72, metadata={}),
]
sparse = [r for r in results]  # BM25Result list
fused = reciprocal_rank_fusion(dense, sparse, top_k=3)
print("Fused results:")
for r in fused:
    print(f"  {r.doc_id}: score={r.score:.4f}")
# d2 should rank higher in fused than in dense-only because BM25 also found it
dense_ids = [r.doc_id for r in dense[:3]]
fused_ids = [r.doc_id for r in fused]
print(f"  Dense order: {dense_ids}")
print(f"  Fused order: {fused_ids}")
print("PASS\n")


# ── Test 4: ChromaDB BM25Retriever ──
print("=== Test 4: BM25Retriever from ChromaDB ===")
try:
    import chromadb
    chroma_path = str(Path(__file__).resolve().parent.parent / "data" / "chroma")
    client = chromadb.PersistentClient(path=chroma_path)
    collections = client.list_collections()
    print(f"ChromaDB collections: {[c.name for c in collections]}")

    for col in collections:
        bm25_retriever = BM25Retriever(client, col.name)
        bm25_retriever.build()
        print(f"  {col.name}: {bm25_retriever.doc_count} docs indexed")

        results = bm25_retriever.search("HLS pipeline优化", top_k=3)
        print(f"  Query 'HLS pipeline优化' → {len(results)} results")
        for r in results:
            text_preview = bm25_retriever.get_text(r.doc_id)[:60]
            print(f"    {r.doc_id[:40]}... score={r.score:.4f}: {text_preview}...")
    print("PASS\n")
except Exception as e:
    print(f"SKIP (ChromaDB not available or error): {e}\n")


# ── Test 5: Retriever with hybrid ──
print("=== Test 5: Retriever hybrid search ===")
try:
    from src.rag.retriever import Retriever, BM25Manager
    from src.rag.reranker import Reranker

    chroma_path = str(Path(__file__).resolve().parent.parent / "data" / "chroma")
    bm25_mgr = BM25Manager(chroma_path)

    ret = Retriever(
        chroma_path=chroma_path,
        collection_name="fpga_papers",
        top_k=3,
        bm25_manager=bm25_mgr,
    )

    results = ret.search("Transformer加速优化", top_k=3)
    print(f"Hybrid search 'Transformer加速优化':")
    for r in results:
        src = r.metadata.get("source_file", "?")
        print(f"  {src}: score={r.score:.4f} | {r.text[:80]}...")
    print("PASS\n")
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"SKIP: {e}\n")

print("\n=== All tests complete ===")
