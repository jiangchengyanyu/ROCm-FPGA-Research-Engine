"""LLM client factory."""

from __future__ import annotations

from src.llm.mock_client import MockLLMClient
from src.llm.vllm_client import VLLMClient


def build_llm_client(config: dict):
    backend = config.get("model", {}).get("backend", "mock")
    if backend == "mock":
        return MockLLMClient()
    if backend == "vllm":
        return VLLMClient.from_config(config)
    raise ValueError(f"Unsupported model backend: {backend}")
