"""OpenAI-compatible vLLM client for ROCm deployment."""

from __future__ import annotations

import time
from typing import Any

import httpx

from src.llm.base import LLMResponse


class VLLMClient:
    backend = "vllm"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model_name: str = "Qwen2.5-14B-Instruct",
        timeout: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "VLLMClient":
        model = config.get("model", {})
        return cls(
            base_url=model.get("base_url", "http://127.0.0.1:8000/v1"),
            model_name=model.get("model_name", "Qwen2.5-14B-Instruct"),
            timeout=int(model.get("timeout", 120)),
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        start = time.perf_counter()
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        url = f"{self.base_url}/chat/completions"
        try:
            response = httpx.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"vLLM request failed at {url}: {exc}") from exc

        latency = time.perf_counter() - start
        data = response.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        output_tokens = usage.get("completion_tokens")
        return LLMResponse(
            text=text,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=output_tokens,
            latency_s=latency,
            tokens_per_second=(output_tokens / latency) if output_tokens else None,
            backend=self.backend,
            raw=data,
        )

