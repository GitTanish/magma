"""Write path: fast-path ingestion and slow-path consolidation.

Fast path embeds and temporal-links each event immediately. Slow path makes
one LLM call over the current event set and writes validated causal links with
provenance (confidence + evidence).

Shortcut: consolidation is one batched call, not per-event async jobs —
correct at demo scale; split per event when the graph outgrows one context.
"""

from __future__ import annotations

import json
import re
from typing import Any

from magma.embed import Embedder
from magma.extract import extract_events
from magma.graph import MemoryEdge, MemoryGraph, MemoryNode, NodeKind

_EPSILON = 1e-3  # order events extracted from one utterance at one timestamp
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)

_SYSTEM = (
    "You infer causal links between memory events. "
    'Reply with JSON only: {"links": [{"cause": "<id>", "effect": "<id>", '
    '"confidence": 0.0-1.0, "evidence": "<short reason>"}]}. '
    "Only link events where one plausibly caused the other. "
    "Use ids exactly as given. When unsure, return no link."
)


def ingest_events(
    graph: MemoryGraph,
    embedder: Embedder,
    extracted: dict[str, list],
    utterances: list[dict],
    *,
    timestamp: float,
    vectors: list | None = None,
) -> list[MemoryNode]:
    """Append pre-extracted events utterance by utterance (1s offsets).

    ``vectors`` optionally supplies embeddings aligned with the flattened
    events (utterance order, then extraction order) so callers can batch-embed
    instead of paying one embedder call per event.
    """
    nodes: list[MemoryNode] = []
    flat_index = 0
    for index, utterance in enumerate(utterances):
        ref = utterance.get("dia_id") or utterance.get("ref")
        speaker = utterance.get("speaker")
        text = utterance.get("text", "")
        for sub_index, event in enumerate(extracted.get(ref, [])):
            attributes: dict[str, Any] = {
                "source_text": text,
                "ref_index": sub_index,
            }
            if speaker:
                attributes["speaker"] = speaker
            if ref:
                attributes["ref"] = ref
            if vectors is not None:
                embedding = vectors[flat_index]
                flat_index += 1
            else:
                embedding = embedder.embed(event.content)
            node = graph.append_event(
                event.content,
                timestamp=float(timestamp) + index * 1.0 + sub_index * _EPSILON,
                embedding=embedding,
                attributes=attributes,
            )
            nodes.append(node)
            for name in event.entities:
                entity = graph.add_entity(name)
                graph.link_entity(node.id, entity.id)
    return nodes


def ingest_text(
    graph: MemoryGraph,
    embedder: Embedder,
    text: str,
    *,
    timestamp: float,
    speaker: str | None = None,
    llm: Any | None = None,
    ref: str | None = None,
) -> list[MemoryNode]:
    """Extract, embed, and append events from one utterance (fast path)."""
    events = extract_events(text, llm=llm, speaker=speaker)
    nodes: list[MemoryNode] = []
    for index, event in enumerate(events):
        attributes: dict[str, Any] = {"source_text": text, "ref_index": index}
        if speaker:
            attributes["speaker"] = speaker
        if ref:
            # Base ref stays stable across extraction splits so eval evidence
            # refs ("s1u3") match retrieved events ("s1u3" + ref_index 0..n).
            attributes["ref"] = ref
        node = graph.append_event(
            event.content,
            timestamp=float(timestamp) + index * _EPSILON,
            embedding=embedder.embed(event.content),
            attributes=attributes,
        )
        nodes.append(node)
        for name in event.entities:
            entity = graph.add_entity(name)
            graph.link_entity(node.id, entity.id)
    return nodes


def ingest_session(
    graph: MemoryGraph,
    embedder: Embedder,
    utterances: list[dict],
    *,
    timestamp: float,
    llm: Any | None = None,
) -> list[MemoryNode]:
    """Ingest one session's utterances, 1s apart so the temporal chain holds.

    Utterances share a session timestamp; ``append_event`` requires strictly
    increasing times, so each utterance is offset by its position.
    """
    nodes: list[MemoryNode] = []
    for index, utterance in enumerate(utterances):
        nodes.extend(
            ingest_text(
                graph,
                embedder,
                utterance["text"],
                timestamp=float(timestamp) + index * 1.0,
                speaker=utterance.get("speaker"),
                llm=llm,
                ref=utterance.get("ref"),
            )
        )
    return nodes


def consolidate(
    graph: MemoryGraph,
    llm: Any,
    *,
    min_confidence: float = 0.5,
) -> list[MemoryEdge]:
    """Infer causal links over all events and write the valid ones.

    Malformed JSON raises. Semantically invalid links (unknown ids,
    self-links, non-events, weak confidence, duplicates) are dropped —
    consolidation must never fail an ingestion because of one bad guess.
    """
    events = [n for n in graph.events()]
    if len(events) < 2:
        return []

    listing = "\n".join(
        f"{n.id} <t:{n.timestamp:g}> {n.content}" for n in events
    )
    raw = llm.chat(f"Events:\n{listing}", system=_SYSTEM, temperature=0.0)

    match = _FENCE_RE.search(raw)
    try:
        payload = json.loads(match.group(1) if match else raw.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(f"consolidation LLM returned invalid JSON: {exc}") from exc

    items = payload.get("links") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ValueError("consolidation LLM response must contain a 'links' list")

    by_id = {n.id: n for n in events if n.kind is NodeKind.EVENT}
    best: dict[tuple[str, str], tuple[float, str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        cause, effect = item.get("cause"), item.get("effect")
        confidence = item.get("confidence")
        if cause not in by_id or effect not in by_id or cause == effect:
            continue
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            continue
        confidence = float(confidence)
        if not (min_confidence <= confidence <= 1.0):
            continue
        key = (cause, effect)
        evidence = str(item.get("evidence", "")).strip()
        if key not in best or confidence > best[key][0]:
            best[key] = (confidence, evidence)

    created: list[MemoryEdge] = []
    for (cause, effect), (confidence, evidence) in sorted(best.items()):
        if graph.has_edge(cause, effect, "causal"):
            continue
        created.append(
            graph.link_causal(cause, effect, confidence, evidence=evidence or None)
        )
    return created
