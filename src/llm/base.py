"""Unified LLM interface used by the agent layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol


@dataclass
class LLMResponse:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_s: float
    tokens_per_second: float | None
    backend: str
    raw: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LLMClient(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        ...

