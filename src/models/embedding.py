"""Embedding model wrapper — for document and query vectorization.

Supports:
- BAAI/bge-large-zh-v1.5 (1024-dim, ~1.3GB, high quality, recommended)
- BAAI/bge-small-zh-v1.5 (512-dim, ~100MB, lightweight fallback)

Both models are Chinese+English bilingual, suitable for searching English papers
with Chinese queries.

Download (China): pip install modelscope
  python -c "from modelscope import snapshot_download; snapshot_download('BAAI/bge-large-zh-v1.5', cache_dir='./models')"

Usage:
  # Auto-detect from settings.yaml
  model = EmbeddingModel.from_yaml("config/settings.yaml")

  # Explicit config
  config = EmbeddingConfig(local_path="./models/BAAI/bge-large-zh-v1___5")
  model = EmbeddingModel(config)
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# bge models require this instruction prefix for asymmetric retrieval
BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


@dataclass
class EmbeddingConfig:
    model_name: str = "BAAI/bge-large-zh-v1.5"
    device: str = "cpu"
    batch_size: int = 16
    dimension: int = 1024
    normalize: bool = True
    fallback_model: str = "BAAI/bge-small-zh-v1.5"
    fallback_dimension: int = 512
    # Local path to pre-downloaded model — if set and exists, skips HuggingFace
    local_path: str = ""


class EmbeddingModel:
    """Thin wrapper around sentence-transformers for embedding text."""

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or EmbeddingConfig()
        self._model = None
        self._current_model_name: str | None = None

    @classmethod
    def from_yaml(cls, yaml_path: str = "config/settings.yaml") -> "EmbeddingModel":
        """Create an EmbeddingModel from the project YAML config file."""
        import yaml

        project_root = Path(__file__).resolve().parent.parent.parent
        full_path = project_root / yaml_path

        with open(full_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        emb = cfg.get("embedding", {})
        local_path = emb.get("local_path", "")
        if local_path and not Path(local_path).is_absolute():
            local_path = str(project_root / local_path)
        config = EmbeddingConfig(
            model_name=emb.get("model_name", cls._default_model_name()),
            device=emb.get("device", "cpu"),
            batch_size=emb.get("batch_size", 16),
            dimension=emb.get("dimension", 1024),
            normalize=emb.get("normalize", True),
            fallback_model=emb.get("fallback_model", "BAAI/bge-small-zh-v1.5"),
            fallback_dimension=emb.get("fallback_dimension", 512),
            local_path=local_path,
        )
        return cls(config)

    @staticmethod
    def _default_model_name() -> str:
        return "BAAI/bge-large-zh-v1.5"

    def _resolve_model_path(self) -> str:
        """Return the best available model path: local_path > model_name."""
        local = self.config.local_path
        if local and Path(local).exists():
            print(f"[INFO] Using local model: {local}")
            return local
        if local:
            print(f"[WARN] Local path '{local}' not found, trying HuggingFace: {self.config.model_name}")
        return self.config.model_name

    def _load_model(self, model_name: str) -> None:
        """Load the sentence-transformers model, with fallback on failure."""
        from sentence_transformers import SentenceTransformer

        resolved = self._resolve_model_path()

        try:
            self._model = SentenceTransformer(
                resolved,
                device=self.config.device,
                trust_remote_code=True,
            )
            self._current_model_name = resolved
            print(f"[INFO] Loaded embedding model: {resolved}")
        except Exception as e:
            if resolved != self.config.fallback_model:
                print(f"[WARN] Failed to load '{resolved}': {e}")
                print(f"[WARN] Falling back to {self.config.fallback_model}")
                try:
                    self._load_model(self.config.fallback_model)
                except Exception:
                    raise RuntimeError(
                        f"Failed to load any embedding model: {e}"
                    ) from e
            else:
                raise RuntimeError(
                    f"Failed to load embedding model ({model_name}): {e}"
                ) from e

    def _ensure_model(self) -> None:
        if self._model is None:
            self._load_model(self.config.model_name)

    @property
    def dimension(self) -> int:
        if self._current_model_name and self.config.fallback_model in self._current_model_name:
            return self.config.fallback_dimension
        return self.config.dimension

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into embeddings. Returns (N, dim) ndarray."""
        self._ensure_model()
        if self._model is None:
            return np.zeros((len(texts), self.dimension), dtype=np.float32)

        vectors = self._model.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )

        if self.config.normalize:
            vectors = self._normalize(vectors)

        return vectors

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        """Encode queries with the bge instruction prefix."""
        prefixed = [f"{BGE_QUERY_INSTRUCTION}{q}" for q in queries]
        return self.encode(prefixed)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query with the bge instruction prefix."""
        return self.encode_queries([query])[0]
