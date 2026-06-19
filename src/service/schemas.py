"""Service data structures."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class AppRequest:
    user_input: str
    task_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

