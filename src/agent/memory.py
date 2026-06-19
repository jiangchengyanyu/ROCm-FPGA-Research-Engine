"""Conversation memory — stores message history for multi-turn Agent sessions.

Supports:
  - Sliding window with max_turns limit
  - Session tracking (system prompt preserved, user/assistant turns managed)
  - Truncation when approaching context limits
"""

from dataclasses import dataclass, field


@dataclass
class ConversationMemory:
    """Stores conversation messages with FIFO eviction."""

    messages: list[dict[str, str]] = field(default_factory=list)
    max_turns: int = 20       # max user-assistant exchanges
    max_messages: int = 40    # hard cap on total messages

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        self._trim()

    def to_context(self) -> list[dict[str, str]]:
        """Return messages for LLM API call."""
        return self.messages.copy()

    def clear(self) -> None:
        """Clear all messages, including system prompt."""
        self.messages.clear()

    def clear_conversation(self) -> None:
        """Keep system prompt, clear only user/assistant/system (observation) turns."""
        system_msgs = [m for m in self.messages if m["role"] == "system"
                       and not m["content"].startswith("Observation:")
                       and not m["content"].startswith("已达到最大")
                       and not m["content"].startswith("现在直接输出")]
        self.messages = system_msgs

    @property
    def turn_count(self) -> int:
        """Number of user-assistant exchanges."""
        user_count = sum(1 for m in self.messages if m["role"] == "user")
        return user_count

    def _trim(self) -> None:
        """Evict oldest non-system messages when exceeding limits."""
        # Count user-assistant turn pairs
        while self.turn_count > self.max_turns:
            # Remove oldest non-system message
            for i, m in enumerate(self.messages):
                if m["role"] != "system":
                    self.messages.pop(i)
                    break
            else:
                break  # only system messages left

        # Hard cap
        while len(self.messages) > self.max_messages:
            for i, m in enumerate(self.messages):
                if m["role"] != "system":
                    self.messages.pop(i)
                    break
            else:
                self.messages.pop(0)  # remove oldest even if system
