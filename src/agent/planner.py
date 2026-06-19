"""Task planner."""

from __future__ import annotations

from src.retrieval.router import route_task


class Planner:
    def plan(self, user_input: str) -> str:
        return route_task(user_input).value

