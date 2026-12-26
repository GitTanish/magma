"""Structured event extraction from a single utterance.

Two modes:

* LLM mode — one JSON-extraction call; malformed output raises ``ValueError``
  (a silently dropped event is worse than a loud failure at write time).
* Heuristic mode (``llm=None``) — the whole utterance becomes one event; the
  speaker and mid-sentence proper nouns become entity mentions. Offline tests
  and demos use this; it is not a substitute for real extraction quality.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_SYSTEM = (
    "You extract memory events from one utterance. "
    "Reply with JSON only: {\"events\": [{\"content\": \"...\", \"entities\": [\"...\"]}]}. "
    "Split the utterance into one event per distinct fact. "
    "Content must be a short factual statement in third person. "
    "Replace first- and second-person pronouns (I, me, my, you, your) with the "
    "speaker's name or the other participant's name — never leave 'me' or 'my' "
    "unresolved, and never drop who did what. "
    "Entities are people, places, and objects explicitly mentioned, plus the speaker."
)

_PROPER_RE = re.compile(r"(?<=[a-z]\s)([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


@dataclass(frozen=True, slots=True)
class ExtractedEvent:
    content: str
    entities: tuple[str, ...] = ()


def extract_events(
    text: str,
    *,
    llm: Any | None = None,
    speaker: str | None = None,
) -> list[ExtractedEvent]:
    """Extract events from ``text``, optionally attributing them to ``speaker``."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    text = text.strip()

    if llm is None:
        return [_heuristic_event(text, speaker)]
    return _llm_events(text, llm, speaker)


def _heuristic_event(text: str, speaker: str | None) -> ExtractedEvent:
    entities: list[str] = []
    seen: set[str] = set()
    candidates = ([speaker] if speaker else []) + _PROPER_RE.findall(text)
    for name in candidates:
        key = name.casefold()
        if key not in seen:
            seen.add(key)
            entities.append(name)
    return ExtractedEvent(content=text, entities=tuple(entities))


def _llm_events(text: str, llm: Any, speaker: str | None) -> list[ExtractedEvent]:
    prompt = f"Utterance (speaker: {speaker or 'unknown'}):\n{text}"
    raw = llm.chat(prompt, system=_SYSTEM, temperature=0.0)

    match = _FENCE_RE.search(raw)
    payload_text = match.group(1) if match else raw.strip()
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"extraction LLM returned invalid JSON: {exc}") from exc

    items = payload.get("events") if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("extraction LLM response must contain a non-empty 'events' list")

    events: list[ExtractedEvent] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each extracted event must be an object")
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("each extracted event needs non-empty string 'content'")
        entities = item.get("entities", [])
        if not isinstance(entities, list) or not all(
            isinstance(name, str) and name.strip() for name in entities
        ):
            raise ValueError("event 'entities' must be a list of non-empty strings")
        events.append(
            ExtractedEvent(
                content=content.strip(),
                entities=tuple(dict.fromkeys(name.strip() for name in entities)),
            )
        )
    return events
