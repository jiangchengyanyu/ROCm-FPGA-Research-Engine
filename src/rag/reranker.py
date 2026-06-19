"""Cross-encoder reranker — refines retrieval results with pairwise scoring.

Uses bge-reranker-v2-m3: takes (query, document) pairs, outputs relevance scores.
Much more accurate than embedding similarity, but slower (can't pre-compute).
"""

from pathlib import Path

from .retriever import SearchResult


class Reranker:
    """Cross-encoder reranker using bge-reranker-v2-m3."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        local_path: str = "",
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.local_path = local_path
        self.device = device
        self._model = None

    def _ensure(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import CrossEncoder

        path = self._resolve_path()
        self._model = CrossEncoder(path, device=self.device)
        print(f"[INFO] Loaded reranker: {path}")

    def _resolve_path(self) -> str:
        if self.local_path:
            p = Path(self.local_path)
            if not p.is_absolute():
                p = Path(__file__).resolve().parent.parent.parent / p
            if p.exists():
                return str(p)
        return self.model_name

    @classmethod
    def from_yaml(cls, yaml_path: str = "config/settings.yaml") -> "Reranker":
        import yaml

        project_root = Path(__file__).resolve().parent.parent.parent
        with open(project_root / yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        r = cfg.get("reranker", {})
        return cls(
            model_name=r.get("model_name", "BAAI/bge-reranker-v2-m3"),
            local_path=r.get("local_path", ""),
            device=r.get("device", "cpu"),
        )

    def rerank(
        self, query: str, candidates: list[SearchResult], top_k: int = 5
    ) -> list[SearchResult]:
        """Re-rank candidates using cross-encoder scoring.

        Args:
            query: Original search query.
            candidates: First-stage retrieval results.
            top_k: Number of results to return after re-ranking.

        Returns:
            Re-ranked top_k SearchResults with updated scores.
        """
        if not candidates:
            return candidates

        self._ensure()
        pairs = [(query, c.text) for c in candidates]
        scores = self._model.predict(pairs, show_progress_bar=False)

        for c, score in zip(candidates, scores):
            c.score = round(float(score), 4)

        candidates.sort(key=lambda r: r.score, reverse=True)
        return candidates[:top_k]
