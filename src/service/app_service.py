"""Thin service wrapper used by UI and scripts."""

from __future__ import annotations

from src.agent.orchestrator import AgentOrchestrator, AgentRunResult
from src.common.config import load_config


class AppService:
    def __init__(self, config_path: str = "configs/default.yaml") -> None:
        self.config = load_config(config_path)
        self.agent = AgentOrchestrator(self.config)

    def run(self, user_input: str, task_id: str | None = None) -> AgentRunResult:
        return self.agent.run(user_input, task_id=task_id)

