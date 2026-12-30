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
import time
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


def extract_session(utterances: list[dict], *, llm: Any) -> dict[str, list[ExtractedEvent]]:
    """Extract events for a whole session in one LLM call, keyed by utterance ref.

    Batching per session (19 calls per LoCoMo conversation instead of ~419)
    keeps extraction affordable and lets the model resolve references across
    nearby utterances. Unknown refs in the reply are rejected.
    """
    if not utterances:
        raise ValueError("utterances must be non-empty")
    refs = [u.get("dia_id") or u.get("ref") for u in utterances]
    if any(not ref for ref in refs) or len(set(refs)) != len(refs):
        raise ValueError("each utterance needs a unique dia_id/ref")

    result: dict[str, list[ExtractedEvent]] = {}
    # Chunk to <=10 utterances: whole-session calls either truncate JSON at
    # small token budgets or exceed per-minute token caps at large ones
    # (measured on Groq free tier, 2026-12-27).
    for start in range(0, len(utterances), 10):
        result.update(_extract_chunk(utterances[start : start + 10], llm, refs[start : start + 10]))
    return result


def _extract_chunk(utterances: list[dict], llm: Any, refs: list[str]) -> dict[str, list[ExtractedEvent]]:
    listing = "\n".join(
        f"{ref} ({u.get('speaker', 'unknown')}): {u.get('text', '')}"
        for ref, u in zip(refs, utterances)
    )
    system = (
        _SYSTEM
        + ' Reply format: {"<ref>": [{"content": "...", "entities": ["..."]}, ...]} '
        + "with one key per utterance ref given."
    )
    raw = None
    for attempt in range(3):
        try:
            raw = llm.chat(
                f"Session utterances:\n{listing}", system=system, temperature=0.0, max_tokens=4096
            )
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))  # rate-limit backoff (429/413)

    match = _FENCE_RE.search(raw)
    try:
        payload = json.loads(match.group(1) if match else raw.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(f"session extraction LLM returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("session extraction response must be a JSON object keyed by ref")

    unknown = set(payload) - set(refs)
    if unknown:
        raise ValueError(f"session extraction returned unknown refs: {sorted(unknown)}")

    result: dict[str, list[ExtractedEvent]] = {}
    for ref in refs:
        items = payload.get(ref, [])
        if not isinstance(items, list):
            raise ValueError(f"extraction for {ref} must be a list")
        events: list[ExtractedEvent] = []
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("content"), str) or not item["content"].strip():
                raise ValueError(f"extracted event for {ref} needs non-empty 'content'")
            entities = item.get("entities", [])
            if not isinstance(entities, list) or not all(isinstance(e, str) and e.strip() for e in entities):
                raise ValueError(f"extracted entities for {ref} must be non-empty strings")
            events.append(
                ExtractedEvent(
                    content=item["content"].strip(),
                    entities=tuple(dict.fromkeys(e.strip() for e in entities)),
                )
            )
        result[ref] = events
    return result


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
