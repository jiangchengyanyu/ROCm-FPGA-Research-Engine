"""Local transformers fallback placeholder.

The competition mainline uses vLLM on ROCm. This client keeps the interface
stable but fails with an explicit message unless it is implemented later.
"""

from __future__ import annotations

from src.llm.base import LLMResponse


class TransformersClient:
    backend = "transformers"

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        raise NotImplementedError(
            "TransformersClient is not part of the P0 path. Use MockLLMClient locally "
            "or VLLMClient on ROCm."
        )

