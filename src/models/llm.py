"""LLM client — talks to vLLM / llama-server via OpenAI-compatible HTTP API.

Both vLLM (H100) and llama-server (AMD Strix Halo) expose the same
/v1/chat/completions endpoint, so this one client works on both platforms.

Usage:
    config = LLMConfig(base_url="http://172.18.20.68:8000/v1", model_name="qwen2.5-7b")
    llm = LLM(config)
    reply = llm.chat([{"role": "user", "content": "介绍一下FPGA"}])

    # Or auto-detect from settings.yaml
    llm = LLM.from_yaml("config/settings.yaml")
"""

from dataclasses import dataclass
from pathlib import Path

import requests


@dataclass
class LLMConfig:
    base_url: str = "http://127.0.0.1:8000/v1"
    model_name: str = "qwen2.5-7b"
    temperature: float = 0.7
    max_tokens: int = 2048
    timeout: int = 60


class LLMError(Exception):
    """Raised when the LLM server returns an error or is unreachable."""


class LLM:
    """HTTP client for vLLM / llama-server OpenAI-compatible API."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()

    @classmethod
    def from_yaml(cls, yaml_path: str = "config/settings.yaml") -> "LLM":
        """Create an LLM client from the project YAML config file."""
        import yaml

        project_root = Path(__file__).resolve().parent.parent.parent
        full_path = project_root / yaml_path

        with open(full_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        llm_cfg = cfg.get("llm", {})
        config = LLMConfig(
            base_url=llm_cfg.get("base_url", "http://127.0.0.1:8000/v1"),
            model_name=llm_cfg.get("model_name", "qwen2.5-7b"),
            temperature=llm_cfg.get("temperature", 0.7),
            max_tokens=llm_cfg.get("max_tokens", 2048),
            timeout=llm_cfg.get("timeout", 60),
        )
        return cls(config)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send messages to the LLM and return the assistant's response text."""
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"

        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.config.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
        }

        try:
            resp = requests.post(
                url,
                json=payload,
                timeout=self.config.timeout,
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
        except requests.ConnectionError:
            raise LLMError(
                f"Cannot connect to LLM server at {url}. "
                "Make sure vLLM / llama-server is running."
            )
        except requests.Timeout:
            raise LLMError(f"LLM server timed out after {self.config.timeout}s")
        except requests.HTTPError:
            detail = resp.text[:500] if resp.text else "no detail"
            raise LLMError(f"LLM server returned {resp.status_code}: {detail}")

        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        """Stream chat completion, yielding content tokens as they arrive.

        Yields:
            str: Content delta tokens.
        """
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"

        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.config.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
            "stream": True,
        }

        try:
            resp = requests.post(
                url,
                json=payload,
                timeout=self.config.timeout,
                headers={"Content-Type": "application/json"},
                stream=True,
            )
            resp.raise_for_status()
        except requests.ConnectionError:
            raise LLMError(f"Cannot connect to LLM server at {url}.")
        except requests.Timeout:
            raise LLMError(f"LLM server timed out after {self.config.timeout}s")

        import json as _json
        # Decode raw bytes as UTF-8 explicitly — iter_lines(decode_unicode=True)
        # falls back to ISO-8859-1 when the server omits charset in Content-Type,
        # which produces garbled Chinese characters.
        for raw_line in resp.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str.strip() == "[DONE]":
                break
            try:
                data = _json.loads(data_str)
                delta = data["choices"][0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    yield content
            except (_json.JSONDecodeError, KeyError, IndexError):
                continue

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Convenience: send a single user prompt, optionally with a system message.

        Args:
            prompt: The user's message.
            system: Optional system prompt.
            temperature: Override default temperature.
            max_tokens: Override default max_tokens.

        Returns:
            The assistant's reply as a string.
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, temperature=temperature, max_tokens=max_tokens)

    def health_check(self) -> bool:
        """Check if the LLM server is reachable and serving models."""
        try:
            url = self.config.base_url.rstrip("/").replace("/v1", "") + "/health"
            resp = requests.get(url, timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False
