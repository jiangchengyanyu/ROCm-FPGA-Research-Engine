"""BM25 sparse retriever — keyword-based search with no extra dependencies.

Uses character bigrams for Chinese and whitespace-split tokens for English,
so it works without jieba or any NLP tokenizer.
"""

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import chromadb


# ── Tokenizer ─────────────────────────────────────────────────────

_CHINESE_CHAR = re.compile(r"[一-鿿㐀-䶿]")
_ENGLISH_TOKEN = re.compile(r"[a-zA-Z0-9_]{2,}")
_PUNCTUATION = re.compile(r"[^\w一-鿿㐀-䶿]+")


def tokenize(text: str) -> list[str]:
    """Tokenize mixed Chinese/English text.

    Chinese → character unigrams + bigrams.
    English → lowercase words (min 2 chars).
    Punctuation → removed.
    """
    tokens: list[str] = []

    # Extract English words
    for match in _ENGLISH_TOKEN.finditer(text):
        tokens.append(match.group(0).lower())

    # Extract Chinese characters
    chinese_chars: list[str] = []
    for match in _CHINESE_CHAR.finditer(text):
        chinese_chars.append(match.group(0))

    # Chinese unigrams
    tokens.extend(chinese_chars)

    # Chinese bigrams
    for i in range(len(chinese_chars) - 1):
        tokens.append(chinese_chars[i] + chinese_chars[i + 1])

    return tokens


# ── BM25 ───────────────────────────────────────────────────────────


@dataclass
class BM25Result:
    doc_id: str
    score: float


class BM25:
    """BM25 Okapi scoring.

    score(D, Q) = sum(IDF(q) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl)))
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[tuple[str, list[str]]] = []  # (doc_id, tokens)
        self._doc_freq: dict[str, int] = defaultdict(int)  # token → how many docs contain it
        self._avgdl: float = 0.0
        self._built: bool = False

    def index(self, documents: list[tuple[str, str]]) -> None:
        """Index documents.

        Args:
            documents: list of (doc_id, text) pairs.
        """
        self._docs = []
        self._doc_freq = defaultdict(int)
        total_len = 0

        for doc_id, text in documents:
            tokens = tokenize(text)
            self._docs.append((doc_id, tokens))
            total_len += len(tokens)

            seen: set[str] = set()
            for t in tokens:
                if t not in seen:
                    self._doc_freq[t] += 1
                    seen.add(t)

        self._avgdl = total_len / max(len(self._docs), 1)
        self._built = True

    def search(self, query: str, top_k: int = 20) -> list[BM25Result]:
        """Search with BM25 scoring. Returns top_k results."""
        if not self._built:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        n = len(self._docs)
        scores: list[BM25Result] = []

        for doc_id, doc_tokens in self._docs:
            dl = len(doc_tokens)
            score = 0.0

            # Count term frequencies in this doc (once, not per query token)
            tf_map: dict[str, int] = {}
            for t in doc_tokens:
                tf_map[t] = tf_map.get(t, 0) + 1

            for qt in query_tokens:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self._doc_freq.get(qt, 0)
                # IDF
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
                # BM25 term score
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                score += idf * numerator / denominator

            scores.append(BM25Result(doc_id=doc_id, score=score))

        scores.sort(key=lambda r: r.score, reverse=True)
        return scores[:top_k]

    @property
    def doc_count(self) -> int:
        return len(self._docs)


# ── ChromaDB-backed BM25 Retriever ─────────────────────────────────


class BM25Retriever:
    """BM25 search backed by a ChromaDB collection.

    Loads all documents from a collection on init, builds BM25 index.
    Re-index when documents are added/removed.
    """

    def __init__(self, client: "chromadb.PersistentClient", collection_name: str) -> None:
        self._client = client
        self._collection_name = collection_name
        self._bm25 = BM25()
        self._id_to_text: dict[str, str] = {}

    def build(self) -> None:
        """Load all documents from ChromaDB and build BM25 index."""
        try:
            col = self._client.get_collection(self._collection_name)
        except Exception:
            self._bm25 = BM25()
            return

        # Get all documents
        result = col.get()
        if not result["ids"]:
            self._bm25 = BM25()
            return

        documents: list[tuple[str, str]] = []
        for doc_id, doc_text in zip(result["ids"], result["documents"] or []):
            text = doc_text or ""
            documents.append((doc_id, text))
            self._id_to_text[doc_id] = text

        self._bm25.index(documents)

    def search(self, query: str, top_k: int = 20) -> list[BM25Result]:
        """Search the BM25 index."""
        return self._bm25.search(query, top_k=top_k)

    def get_text(self, doc_id: str) -> str:
        return self._id_to_text.get(doc_id, "")

    @property
    def doc_count(self) -> int:
        return self._bm25.doc_count


# ── RRF Fusion ─────────────────────────────────────────────────────

def reciprocal_rank_fusion(
    dense_results: list,  # list[SearchResult]
    sparse_results: list[BM25Result],
    k: int = 60,
    top_k: int = 5,
    dense_weight: float = 0.6,
    sparse_weight: float = 0.4,
) -> list:  # list[SearchResult]
    """Fuse dense and sparse results with weighted RRF.

    RRF(d) = dense_w * sum(1/(k+rank_dense)) + sparse_w * sum(1/(k+rank_sparse))

    Args:
        dense_results: Results from dense (embedding) retrieval.
        sparse_results: Results from BM25 retrieval.
        k: RRF constant (default 60).
        top_k: Number of final results.
        dense_weight: Weight for dense ranker.
        sparse_weight: Weight for sparse ranker.

    Returns:
        dense_results re-ordered by fused score, trimmed to top_k.
    """
    if not sparse_results:
        return dense_results[:top_k]
    if not dense_results:
        # Can't return BM25Result as SearchResult without metadata
        return dense_results[:top_k]

    # Build dense lookup
    dense_lookup: dict[str, tuple[int, object]] = {}
    for rank, r in enumerate(dense_results, 1):
        dense_lookup[r.doc_id] = (rank, r)

    # Build sparse lookup
    sparse_lookup: dict[str, int] = {}
    for rank, r in enumerate(sparse_results, 1):
        sparse_lookup[r.doc_id] = rank

    # Compute fused scores
    fused: dict[str, tuple[float, object]] = {}
    for doc_id, (dense_rank, result) in dense_lookup.items():
        score = dense_weight / (k + dense_rank)
        if doc_id in sparse_lookup:
            score += sparse_weight / (k + sparse_lookup[doc_id])
        fused[doc_id] = (score, result)

    for doc_id, sparse_rank in sparse_lookup.items():
        if doc_id not in fused:
            score = sparse_weight / (k + sparse_rank)
            fused[doc_id] = (score, dense_lookup.get(doc_id, (0, None))[1])

    # Sort by fused score descending
    sorted_items = sorted(fused.values(), key=lambda x: x[0], reverse=True)

    results = []
    for score, result in sorted_items[:top_k]:
        if result is not None:
            result.score = round(score, 4)
            results.append(result)

    return results
