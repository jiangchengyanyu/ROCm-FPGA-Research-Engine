"""Hybrid retriever — dense vector search against ChromaDB with optional reranking.

Supports three retrieval modes:
  1. Dense only: embedding → ChromaDB HNSW → top_k
  2. Dense + Rerank: embedding → top_k_initial → reranker → top_k
  3. Hybrid (Dense + BM25 + RRF + Rerank): dense + sparse → RRF → reranker → top_k
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
import time

import numpy as np

if TYPE_CHECKING:
    from src.rag.reranker import Reranker
    from src.rag.bm25 import BM25Retriever


@dataclass
class SearchResult:
    doc_id: str
    text: str
    score: float
    metadata: dict


class BM25Manager:
    """Manages per-collection BM25 indexes, lazily built."""

    def __init__(self, chroma_path: str) -> None:
        self._chroma_path = chroma_path
        self._indexes: dict[str, "BM25Retriever"] = {}

    def _get_client(self):
        import chromadb
        return chromadb.PersistentClient(path=self._chroma_path)

    def get(self, collection_name: str) -> "BM25Retriever":
        """Get or build BM25 index for a collection."""
        if collection_name not in self._indexes:
            from src.rag.bm25 import BM25Retriever
            bm25 = BM25Retriever(self._get_client(), collection_name)
            bm25.build()
            self._indexes[collection_name] = bm25
        return self._indexes[collection_name]

    def invalidate(self, collection_name: str | None = None) -> None:
        """Clear cached index(es) after data changes."""
        if collection_name:
            self._indexes.pop(collection_name, None)
        else:
            self._indexes.clear()


class Retriever:
    """Searches the FPGA knowledge base using dense embeddings + optional BM25 + reranking."""

    def __init__(
        self,
        chroma_path: str = "data/chroma",
        collection_name: str = "fpga_papers",
        top_k: int = 5,
        reranker: "Reranker | None" = None,
        top_k_initial: int = 20,
        bm25_manager: "BM25Manager | None" = None,
    ) -> None:
        self._chroma_path = chroma_path
        self._collection_name = collection_name
        self.top_k = top_k
        self.reranker = reranker
        self.top_k_initial = top_k_initial
        self.bm25 = bm25_manager
        self._model = None
        self._client = None
        self._collection = None

    def _ensure(self) -> None:
        import chromadb
        from src.models.embedding import EmbeddingModel

        if self._model is None:
            chroma = Path(self._chroma_path)
            if not chroma.is_absolute():
                project_root = Path(__file__).resolve().parent.parent.parent
                chroma = project_root / chroma
            self._chroma_path = str(chroma)

            self._model = EmbeddingModel.from_yaml()
            self._client = chromadb.PersistentClient(path=self._chroma_path)
            self._collection = self._client.get_collection(self._collection_name)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        collection: str | None = None,
        use_rerank: bool = False,
        use_hybrid: bool = False,
        metadata_filter: dict | None = None,
        return_trace: bool = False,
    ):
        """Search the knowledge base.

        Args:
            query: Natural language query.
            top_k: Number of results. Defaults to self.top_k.
            collection: Override collection name.
            use_rerank: If True and reranker is configured, does two-stage retrieval.
            use_hybrid: If True and BM25 is configured, fuses dense + sparse via RRF.
            metadata_filter: Optional dict of metadata key-value pairs to filter by.
                e.g. {"year": "2024"}, {"doc_type": "paper"}, {"authors": {"$contains": "Zhang"}}

        Returns:
            List of SearchResult, sorted by relevance.
        """
        trace = None
        total_start = time.perf_counter()
        if return_trace:
            from src.rag.retrieval_trace import RetrievalTrace
            trace = RetrievalTrace(query=query)

        self._ensure()
        k = top_k or self.top_k

        # Two-stage: retrieve more candidates for reranking
        fetch_k = self.top_k_initial if (use_rerank and self.reranker) else k

        col = self._collection
        if collection and collection != self._collection_name:
            col = self._client.get_collection(collection)
            col_name = collection
        else:
            col_name = self._collection_name

        # Build ChromaDB where filter
        chroma_where, post_filters = self._build_filter(metadata_filter)

        # Dense retrieval
        t0 = time.perf_counter()
        vec = self._model.encode_queries([query])
        if trace:
            trace.timing_ms["embedding"] = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        results = col.query(
            query_embeddings=vec.tolist(),
            n_results=fetch_k,
            where=chroma_where,
        )
        if trace:
            trace.timing_ms["dense"] = round((time.perf_counter() - t0) * 1000, 3)

        hits = []
        for doc_id, dist, doc_text, meta in zip(
            results["ids"][0],
            results["distances"][0],
            results["documents"][0],
            results["metadatas"][0],
        ):
            if meta is None:
                meta = {}
            # Apply post-filters (e.g. $contains)
            if not self._match_post_filters(meta, post_filters):
                continue
            hits.append(SearchResult(
                doc_id=doc_id,
                text=doc_text,
                score=round(1.0 - dist, 4),
                metadata=meta,
            ))
        if trace:
            from src.rag.retrieval_trace import result_to_trace
            trace.dense_results = [result_to_trace(h) for h in hits]

        # Hybrid: auto-enabled when BM25 is configured
        if (use_hybrid or self.bm25 is not None) and self.bm25:
            t0 = time.perf_counter()
            bm25_retriever = self.bm25.get(col_name)
            sparse_results = bm25_retriever.search(query, top_k=max(fetch_k, k))
            if trace:
                trace.timing_ms["bm25"] = round((time.perf_counter() - t0) * 1000, 3)
                from src.rag.retrieval_trace import TraceResult
                trace.bm25_results = [
                    TraceResult(
                        doc_id=r.doc_id,
                        source_file=r.doc_id,
                        title="",
                        score=float(r.score),
                        excerpt=bm25_retriever.get_text(r.doc_id)[:280],
                    )
                    for r in sparse_results
                ]
            from src.rag.bm25 import reciprocal_rank_fusion
            t0 = time.perf_counter()
            hits = reciprocal_rank_fusion(
                hits, sparse_results, top_k=max(fetch_k, k),
            )
            if trace:
                trace.timing_ms["rrf"] = round((time.perf_counter() - t0) * 1000, 3)
                from src.rag.retrieval_trace import result_to_trace
                trace.rrf_results = [result_to_trace(h) for h in hits]

        # Stage 2: rerank
        if use_rerank and self.reranker and len(hits) > k:
            t0 = time.perf_counter()
            hits = self.reranker.rerank(query, hits, top_k=k)
            if trace:
                trace.timing_ms["rerank"] = round((time.perf_counter() - t0) * 1000, 3)
                from src.rag.retrieval_trace import result_to_trace
                trace.rerank_results = [result_to_trace(h) for h in hits]

        if trace:
            from src.rag.retrieval_trace import result_to_trace
            trace.final_context = [result_to_trace(h) for h in hits[:k]]
            trace.timing_ms["total"] = round((time.perf_counter() - total_start) * 1000, 3)
            return hits, trace
        return hits

    @staticmethod
    def _build_filter(metadata_filter: dict | None) -> tuple[dict | None, dict]:
        """Build ChromaDB where clause and extract post-filters.

        ChromaDB supports exact match via `where`. Operators like $contains,
        $gte, $lte need post-filtering.
        """
        if not metadata_filter:
            return None, {}

        chroma_where = {}
        post_filters = {}

        for key, value in metadata_filter.items():
            if isinstance(value, dict):
                # Operators like {"$contains": "Zhang"}, {"$gte": "2023"}
                post_filters[key] = value
            elif isinstance(value, list):
                # ChromaDB $in operator
                chroma_where[key] = {"$in": value}
            else:
                chroma_where[key] = value

        return chroma_where if chroma_where else None, post_filters

    @staticmethod
    def _match_post_filters(metadata: dict, post_filters: dict) -> bool:
        """Check if metadata passes post-filters ($contains, $gte, $lte, etc.)."""
        if not post_filters:
            return True

        for key, condition in post_filters.items():
            val = metadata.get(key)
            if val is None:
                return False

            if "$contains" in condition:
                if condition["$contains"].lower() not in str(val).lower():
                    return False
            if "$gte" in condition:
                try:
                    if float(val) < float(condition["$gte"]):
                        return False
                except (ValueError, TypeError):
                    return False
            if "$lte" in condition:
                try:
                    if float(val) > float(condition["$lte"]):
                        return False
                except (ValueError, TypeError):
                    return False
            if "$gt" in condition:
                try:
                    if float(val) <= float(condition["$gt"]):
                        return False
                except (ValueError, TypeError):
                    return False
            if "$lt" in condition:
                try:
                    if float(val) >= float(condition["$lt"]):
                        return False
                except (ValueError, TypeError):
                    return False
            if "$ne" in condition:
                if str(val) == str(condition["$ne"]):
                    return False

        return True

    def search_all(
        self, query: str, top_k: int | None = None, use_rerank: bool = False,
        use_hybrid: bool = False,
    ) -> list[SearchResult]:
        """Search across all collections, merge and optionally rerank with BM25 fusion."""
        self._ensure()
        k = top_k or self.top_k

        fetch_k = self.top_k_initial if (use_rerank and self.reranker) else k

        all_hits: list[SearchResult] = []
        for col in self._client.list_collections():
            try:
                hits = self.search(
                    query, top_k=fetch_k, collection=col.name,
                    use_hybrid=use_hybrid,
                )
                all_hits.extend(hits)
            except Exception:
                pass

        all_hits.sort(key=lambda r: r.score, reverse=True)

        if use_rerank and self.reranker and len(all_hits) > k:
            all_hits = self.reranker.rerank(query, all_hits, top_k=k)

        return all_hits[:k]
