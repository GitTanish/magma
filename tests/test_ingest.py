"""Tests for fast-path ingestion and LLM consolidation."""

from __future__ import annotations

import numpy as np
import pytest

from magma import EdgeType, MemoryGraph
from magma.embed import HashEmbedder
from magma.ingest import consolidate, ingest_session, ingest_text


class StubLLM:
    def __init__(self, response: str) -> None:
        self.response = response

    def chat(self, prompt: str, *, system: str | None = None, **kwargs) -> str:
        return self.response


def make_embedder() -> HashEmbedder:
    return HashEmbedder(dimension=32)


def test_ingest_appends_event_with_embedding_and_temporal_edge():
    graph = MemoryGraph()
    embedder = make_embedder()

    first = ingest_text(graph, embedder, "I landed in Osaka.", timestamp=100)
    second = ingest_text(graph, embedder, "I took the train.", timestamp=200)

    assert len(first) == 1 and len(second) == 1
    assert first[0].embedding is not None
    assert first[0].embedding.shape == (32,)
    assert graph.has_edge(first[0].id, second[0].id, EdgeType.TEMPORAL)


def test_ingest_links_speaker_and_extracted_entities():
    graph = MemoryGraph()

    nodes = ingest_text(
        graph,
        make_embedder(),
        "Melanie plays violin.",
        timestamp=1,
        speaker="Melanie",
    )

    assert graph.get_entity("Melanie") is not None
    entity = graph.get_entity("Melanie")
    assert graph.has_edge(nodes[0].id, entity.id, EdgeType.ENTITY)


def test_ingest_llm_multi_event_utterance_keeps_order():
    graph = MemoryGraph()
    llm = StubLLM(
        '{"events": ['
        '{"content": "My flight was cancelled.", "entities": []}, '
        '{"content": "I missed the wedding.", "entities": ["wedding"]}]}'
    )

    nodes = ingest_text(
        graph, make_embedder(), "Flight cancelled, missed wedding.", timestamp=50, llm=llm, ref="s1u2"
    )

    assert len(nodes) == 2
    assert nodes[0].timestamp < nodes[1].timestamp
    assert graph.has_edge(nodes[0].id, nodes[1].id, EdgeType.TEMPORAL)
    # base ref stays stable across extraction splits (eval evidence matching)
    assert nodes[0].attributes["ref"] == "s1u2"
    assert nodes[1].attributes["ref"] == "s1u2"
    assert nodes[0].attributes["ref_index"] == 0
    assert nodes[1].attributes["ref_index"] == 1


def test_ingest_rejects_out_of_order_timestamp():
    graph = MemoryGraph()
    ingest_text(graph, make_embedder(), "later", timestamp=200)

    with pytest.raises(ValueError, match="timestamp"):
        ingest_text(graph, make_embedder(), "earlier", timestamp=100)


def test_ingest_session_handles_shared_session_timestamp():
    graph = MemoryGraph()
    utterances = [
        {"ref": "s1u1", "speaker": "Melanie", "text": "I moved to Kyoto."},
        {"ref": "s1u2", "speaker": "Jordan", "text": "I visited Osaka."},
        {"ref": "s1u3", "speaker": "Melanie", "text": "We hiked together."},
    ]

    nodes = ingest_session(graph, make_embedder(), utterances, timestamp=1_000)

    assert len(nodes) == 3
    assert graph.has_edge(nodes[0].id, nodes[1].id, EdgeType.TEMPORAL)
    assert graph.has_edge(nodes[1].id, nodes[2].id, EdgeType.TEMPORAL)
    assert [n.attributes["ref"] for n in nodes] == ["s1u1", "s1u2", "s1u3"]


def test_ingest_events_from_preextracted_events():
    from magma.ingest import ingest_events
    from magma.extract import ExtractedEvent

    graph = MemoryGraph()
    extracted = {
        "D1:1": [ExtractedEvent("Melanie moved to Kyoto.", ("Melanie", "Kyoto"))],
        "D1:2": [ExtractedEvent("Melanie plays violin.", ("Melanie",))],
    }
    utterances = [
        {"dia_id": "D1:1", "speaker": "Melanie", "text": "I moved to Kyoto."},
        {"dia_id": "D1:2", "speaker": "Melanie", "text": "I play violin."},
    ]

    nodes = ingest_events(
        graph, make_embedder(), extracted, utterances, timestamp=1_000
    )

    assert len(nodes) == 2
    assert graph.has_edge(nodes[0].id, nodes[1].id, EdgeType.TEMPORAL)
    assert graph.get_entity("Kyoto") is not None
    assert nodes[0].attributes["ref"] == "D1:1"


def test_consolidate_adds_causal_links_with_evidence():
    graph = MemoryGraph()
    embedder = make_embedder()
    cause = ingest_text(graph, embedder, "My flight was cancelled.", timestamp=1)[0]
    effect = ingest_text(graph, embedder, "I missed the wedding.", timestamp=2)[0]
    llm = StubLLM(
        f'{{"links": [{{"cause": "{cause.id}", "effect": "{effect.id}", '
        f'"confidence": 0.9, "evidence": "cancellation caused the missed wedding"}}]}}'
    )

    edges = consolidate(graph, llm)

    assert len(edges) == 1
    edge = graph.edge(cause.id, effect.id, EdgeType.CAUSAL)
    assert edge is not None
    assert edge.weight == pytest.approx(0.9)
    assert edge.attributes["evidence"] == "cancellation caused the missed wedding"


def test_consolidate_drops_invalid_and_low_confidence_links():
    graph = MemoryGraph()
    embedder = make_embedder()
    first = ingest_text(graph, embedder, "A happened.", timestamp=1)[0]
    second = ingest_text(graph, embedder, "B happened.", timestamp=2)[0]
    llm = StubLLM(
        '{"links": ['
        f'{{"cause": "{first.id}", "effect": "ghost", "confidence": 0.9, "evidence": "x"}}, '
        f'{{"cause": "{first.id}", "effect": "{first.id}", "confidence": 0.9, "evidence": "x"}}, '
        f'{{"cause": "{first.id}", "effect": "{second.id}", "confidence": 0.2, "evidence": "weak"}}'
        "]}"
    )

    edges = consolidate(graph, llm, min_confidence=0.5)

    assert edges == []
    assert not graph.has_edge(first.id, second.id, EdgeType.CAUSAL)


def test_consolidate_is_idempotent():
    graph = MemoryGraph()
    embedder = make_embedder()
    first = ingest_text(graph, embedder, "A happened.", timestamp=1)[0]
    second = ingest_text(graph, embedder, "B happened.", timestamp=2)[0]
    llm = StubLLM(
        f'{{"links": [{{"cause": "{first.id}", "effect": "{second.id}", '
        f'"confidence": 0.8, "evidence": "why"}}]}}'
    )

    consolidate(graph, llm)
    stats = graph.stats()
    again = consolidate(graph, llm)

    assert again == []
    assert graph.stats() == stats
