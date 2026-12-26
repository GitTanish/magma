"""Tests for intent routing, anchor retrieval, and beam traversal."""

from __future__ import annotations

import pytest

from magma import MemoryGraph
from magma.config import RetrievalConfig
from magma.embed import HashEmbedder
from magma.ingest import consolidate, ingest_session, ingest_text
from magma.retrieve import (
    beam_search,
    find_anchors,
    parse_time_range,
    route_intent,
)


class StubLLM:
    def __init__(self, response: str) -> None:
        self.response = response

    def chat(self, prompt: str, *, system: str | None = None, **_) -> str:
        return self.response


def build_tiny_graph() -> tuple[MemoryGraph, HashEmbedder]:
    graph = MemoryGraph()
    embedder = HashEmbedder(dimension=64)
    ingest_session(
        graph,
        embedder,
        [
            {"ref": "s1u1", "speaker": "Melanie", "text": "My flight was cancelled because of the storm."},
            {"ref": "s1u2", "speaker": "Jordan", "text": "I missed my brother's wedding."},
            {"ref": "s1u3", "speaker": "Melanie", "text": "Melanie plays violin in an orchestra."},
        ],
        timestamp=1_672_876_800,
    )
    ingest_session(
        graph,
        embedder,
        [
            {"ref": "s2u1", "speaker": "Melanie", "text": "Aya visited Kyoto in May 2023."},
            {"ref": "s2u2", "speaker": "Jordan", "text": "Jordan adopted a rescue dog named Miso."},
        ],
        timestamp=1_685_664_000,
    )
    return graph, embedder


def test_router_heuristic_intents():
    assert route_intent("Why did Jordan miss the wedding?") == "WHY"
    assert route_intent("When did Melanie move to Kyoto?") == "WHEN"
    assert route_intent("Who plays the violin?") == "ENTITY"
    assert route_intent("What does Melanie play?") == "ENTITY"
    assert route_intent("Tell me about the orchestra.") == "SEMANTIC"


def test_router_llm_override_and_fallback():
    assert route_intent("Hmm.", llm=StubLLM("WHY")) == "WHY"
    assert route_intent("Why?", llm=StubLLM("banana")) == "WHY"  # heuristic fallback


def test_parse_time_range_month_and_year():
    start, end = parse_time_range("When did Aya visit in May 2023?")
    assert start < end
    mid = (start + end) / 2
    assert 1_683_000_000 < mid < 1_685_000_000  # around May 2023


def test_parse_time_range_none_without_date():
    assert parse_time_range("Who plays violin?") is None


def test_anchors_fuse_vector_and_keyword():
    graph, embedder = build_tiny_graph()

    anchors = find_anchors(graph, embedder, "violin orchestra", RetrievalConfig())

    assert anchors
    top_text = graph.get(anchors[0]).content
    assert "violin" in top_text


def test_anchors_respect_time_range():
    graph, embedder = build_tiny_graph()
    config = RetrievalConfig()
    query = "When did Aya visit Kyoto in May 2023?"

    anchors = find_anchors(graph, embedder, query, config)

    assert anchors
    top = graph.get(anchors[0])
    assert top.attributes.get("ref") == "s2u1"


def test_beam_why_prefers_causal_reverse_path():
    graph, embedder = build_tiny_graph()
    cause = graph.events()[0]   # flight cancelled
    effect = graph.events()[1]  # missed wedding
    llm = StubLLM(
        f'{{"links": [{{"cause": "{cause.id}", "effect": "{effect.id}", '
        f'"confidence": 0.9, "evidence": "cancellation caused missed wedding"}}]}}'
    )
    consolidate(graph, llm)

    result = beam_search(
        graph,
        embedder,
        "Why did Jordan miss the wedding?",
        RetrievalConfig(),
        intent="WHY",
        anchors=[effect.id],
    )

    ids = [node.id for node in result.nodes]
    assert cause.id in ids
    assert result.paths[cause.id][0] == effect.id  # reached by walking backwards


def test_beam_when_prefers_temporal_neighbours():
    graph, embedder = build_tiny_graph()
    middle = graph.events()[2]

    result = beam_search(
        graph,
        embedder,
        "When did Melanie play violin?",
        RetrievalConfig(),
        intent="WHEN",
        anchors=[middle.id],
    )

    assert result.nodes[0].id == middle.id
    temporal_kinds = {
        graph.get(path[-2]).content for path in result.paths.values() if len(path) > 1
    }
    assert temporal_kinds  # traversal happened along some edges


def test_beam_respects_depth_and_budget():
    graph, embedder = build_tiny_graph()
    config = RetrievalConfig(max_depth=1, traversal_budget=3)

    result = beam_search(
        graph, embedder, "violin", config, intent="SEMANTIC", anchors=[graph.events()[0].id]
    )

    assert all(len(path) <= 2 for path in result.paths.values())


def test_beam_paths_never_repeat_nodes():
    graph, embedder = build_tiny_graph()

    result = beam_search(
        graph, embedder, "violin orchestra Kyoto", RetrievalConfig(), intent="SEMANTIC"
    )

    for path in result.paths.values():
        assert len(path) == len(set(path))


def test_beam_without_anchors_finds_its_own():
    graph, embedder = build_tiny_graph()

    result = beam_search(
        graph, embedder, "rescue dog Miso", RetrievalConfig(), intent="ENTITY"
    )

    assert result.nodes
    assert "Miso" in result.nodes[0].content
