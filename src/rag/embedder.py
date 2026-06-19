"""Embedding model wrapper — produces dense vectors for documents and queries.

This is a thin wrapper around src.models.embedding.EmbeddingModel that provides
the interface expected by the RAG pipeline (retriever, chunker, ingest).
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from src.models.embedding import EmbeddingModel, EmbeddingConfig


class Embedder:
    """Wraps EmbeddingModel with the interface expected by the RAG pipeline."""

    def __init__(self, model: EmbeddingModel | None = None) -> None:
        """Initialize with an optional pre-loaded EmbeddingModel.

        If no model is provided, creates one with default config.
        """
        self._model = model or EmbeddingModel()
        self.model_name = self._model.config.model_name
        self.dimension = self._model.dimension

    def embed_batch(self, texts: list[str]) -> "np.ndarray":
        """Encode a batch of documents (without query instruction prefix).

        Used for indexing documents into the vector store.
        """
        return self._model.encode(texts)

    def embed_queries(self, queries: list[str]) -> "np.ndarray":
        """Encode queries with the bge instruction prefix.

        Used at search time for query vectorization.
        """
        return self._model.encode_queries(queries)

    def embed_query(self, query: str) -> "np.ndarray":
        """Encode a single query with the bge instruction prefix."""
        return self._model.encode_query(query)
