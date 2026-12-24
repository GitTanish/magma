"""Tests for structured event extraction (LLM JSON + heuristic fallback)."""

from __future__ import annotations

import pytest

from magma.extract import ExtractedEvent, extract_events


class StubLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list = []

    def chat(self, prompt: str, *, system: str | None = None, **kwargs) -> str:
        self.calls.append((prompt, system))
        return self.response


def test_llm_extraction_parses_events_and_entities():
    llm = StubLLM(
        '{"events": [{"content": "Melanie moved to Kyoto.", '
        '"entities": ["Melanie", "Kyoto"]}]}'
    )

    events = extract_events("Melanie moved to Kyoto.", llm=llm, speaker="Melanie")

    assert events == [
        ExtractedEvent(content="Melanie moved to Kyoto.", entities=("Melanie", "Kyoto"))
    ]


def test_llm_extraction_tolerates_code_fences():
    llm = StubLLM('```json\n{"events": [{"content": "It rained.", "entities": []}]}\n```')

    events = extract_events("It rained.", llm=llm)

    assert len(events) == 1
    assert events[0].content == "It rained."


def test_llm_extraction_rejects_malformed_json():
    llm = StubLLM("not json at all")

    with pytest.raises(ValueError, match="extract"):
        extract_events("hello", llm=llm)


def test_llm_extraction_rejects_empty_content():
    llm = StubLLM('{"events": [{"content": "  ", "entities": []}]}')

    with pytest.raises(ValueError, match="content"):
        extract_events("hello", llm=llm)


def test_heuristic_fallback_keeps_utterance_and_speaker():
    events = extract_events("I moved to Kyoto last April.", speaker="Melanie")

    assert len(events) == 1
    assert events[0].content == "I moved to Kyoto last April."
    assert "Melanie" in events[0].entities


def test_heuristic_fallback_finds_mid_sentence_proper_nouns():
    events = extract_events("My sister Melanie plays violin in Kyoto.")

    assert "Melanie" in events[0].entities
    assert "Kyoto" in events[0].entities


def test_extract_rejects_blank_text():
    with pytest.raises(ValueError, match="non-empty"):
        extract_events("   ")
