"""Repair loop helper."""

from __future__ import annotations

from src.agent.prompts import build_repair_messages
from src.llm.base import LLMClient, LLMResponse


class Repairer:
    def __init__(self, llm: LLMClient, temperature: float = 0.0, max_tokens: int = 2048) -> None:
        self.llm = llm
        self.temperature = temperature
        self.max_tokens = max_tokens

    def repair(self, user_input: str, generated_code: str, repair_hint: str) -> LLMResponse:
        messages = build_repair_messages(user_input, generated_code, repair_hint)
        return self.llm.generate(messages, temperature=self.temperature, max_tokens=self.max_tokens)

