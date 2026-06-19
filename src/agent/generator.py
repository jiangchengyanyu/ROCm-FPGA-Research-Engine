"""Answer/code generation wrapper."""

from __future__ import annotations

from src.agent.prompts import build_generation_messages
from src.llm.base import LLMClient, LLMResponse
from src.retrieval.evidence_pack import EvidencePack


class Generator:
    def __init__(self, llm: LLMClient, temperature: float = 0.0, max_tokens: int = 2048) -> None:
        self.llm = llm
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, user_input: str, evidence_pack: EvidencePack) -> LLMResponse:
        messages = build_generation_messages(user_input, evidence_pack)
        return self.llm.generate(messages, temperature=self.temperature, max_tokens=self.max_tokens)

