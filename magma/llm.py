"""OpenAI-compatible LLM client for Groq, NVIDIA NIM, and local servers.

Thin wrapper over the ``openai`` SDK: one ``complete()`` call returning the
assistant text. The SDK client is lazily constructed (and injectable for tests)
so importing this module never touches the network.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from magma.config import LLMConfig


class LLMClient:
    """Chat-completion client bound to one ``LLMConfig``."""

    def __init__(self, config: LLMConfig, *, client: Any | None = None) -> None:
        self._config = config
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "openai package is required for LLMClient; "
                    "install it with `pip install openai`"
                ) from exc
            client = OpenAI(
                base_url=config.base_url,
                api_key=config.api_key or "not-needed",
                timeout=config.timeout_seconds,
            )
        self._client = client

    @property
    def config(self) -> LLMConfig:
        return self._config

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send chat messages and return the assistant's text."""
        if isinstance(messages, (str, Mapping)) or not messages:
            raise ValueError("messages must be a non-empty sequence of chat messages")
        normalized = [_normalize_message(message) for message in messages]

        token_budget = (
            self._config.max_tokens if max_tokens is None else max_tokens
        )
        for attempt in range(2):
            response = self._client.chat.completions.create(
                model=self._config.model,
                messages=normalized,
                temperature=self._config.temperature if temperature is None else temperature,
                max_tokens=token_budget,
            )
            if not response.choices:
                raise ValueError("LLM returned no choices")
            content = response.choices[0].message.content
            if content is not None and content.strip():
                return content.strip()
            # Reasoning models can exhaust the budget on thinking with no
            # visible text; retry once with a larger budget before failing.
            token_budget *= 4
        raise ValueError(
            "LLM returned empty content; "
            "reasoning models may need a larger max_tokens budget"
        )

    def chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Convenience wrapper: one system (optional) + one user message."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.complete(messages, temperature=temperature, max_tokens=max_tokens)


def _normalize_message(message: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(message, Mapping):
        raise ValueError("each message must be a mapping with role and content")
    role = message.get("role")
    content = message.get("content")
    if not isinstance(role, str) or not role.strip():
        raise ValueError("each message needs a non-empty role")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("each message needs non-empty string content")
    return {"role": role, "content": content}
