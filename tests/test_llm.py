from types import SimpleNamespace

import pytest

from magma.config import LLMConfig
from magma.llm import LLMClient


class StubCompletions:
    def __init__(self, content: str | None = "pong") -> None:
        self.content = content
        self.kwargs: dict | None = None
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        self.kwargs = kwargs
        content = self.content
        if isinstance(self.content, list):
            content = self.content.pop(0) if self.content else None
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class StubClient:
    def __init__(self, content: str | None = "pong") -> None:
        self.completions = StubCompletions(content)
        self.chat = SimpleNamespace(completions=self.completions)


def make_client(content: str | None = "pong") -> tuple[LLMClient, StubClient]:
    config = LLMConfig(
        provider="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        model="openai/gpt-oss-20b",
        temperature=0.2,
        max_tokens=256,
        timeout_seconds=10.0,
    )
    stub = StubClient(content)
    return LLMClient(config, client=stub), stub


def test_complete_passes_config_and_returns_text() -> None:
    client, stub = make_client()

    result = client.complete([{"role": "user", "content": "ping"}])

    assert result == "pong"
    assert stub.completions.kwargs == {
        "model": "openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": "ping"}],
        "temperature": 0.2,
        "max_tokens": 256,
    }


def test_complete_allows_per_call_overrides() -> None:
    client, stub = make_client()

    client.complete(
        [{"role": "user", "content": "ping"}], temperature=0.7, max_tokens=512
    )

    assert stub.completions.kwargs["temperature"] == 0.7
    assert stub.completions.kwargs["max_tokens"] == 512


def test_chat_builds_system_and_user_messages() -> None:
    client, stub = make_client()

    assert client.chat("ping", system="Be brief.") == "pong"
    assert stub.completions.kwargs["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "ping"},
    ]


def test_complete_rejects_empty_messages_and_empty_content() -> None:
    client, _ = make_client()
    with pytest.raises(ValueError):
        client.complete([])
    with pytest.raises(ValueError):
        client.chat("")

    empty_client, _ = make_client(content="  ")
    with pytest.raises(ValueError, match="empty content"):
        empty_client.complete([{"role": "user", "content": "ping"}])


def test_complete_retries_with_larger_budget_on_empty_content() -> None:
    client, stub = make_client(content=["", "thinking done"])
    stub.completions.content = ["", "thinking done"]

    result = client.complete([{"role": "user", "content": "ping"}])

    assert result == "thinking done"
    assert stub.completions.calls[0]["max_tokens"] == 256
    assert stub.completions.calls[1]["max_tokens"] == 1024
