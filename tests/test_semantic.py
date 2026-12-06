"""Tests for semantic graph construction from event embeddings."""

from __future__ import annotations

import numpy as np
import pytest

from magma import EdgeType, MemoryGraph
from magma.semantic import build_semantic_edges


class StubEmbedder:
    """Deterministic embedder that maps exact text to a fixed vector."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.dimension = len(next(iter(vectors.values())))

    def encode(self, texts):
        return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)


def make_graph() -> tuple[MemoryGraph, object, object, object]:
    graph = MemoryGraph()
    first = graph.add_event("first", timestamp=1)
    second = graph.add_event("second", timestamp=2)
    third = graph.add_event("third", timestamp=3)
    return graph, first, second, third


def test_builds_semantic_edges_above_threshold():
    graph, first, second, third = make_graph()
    embedder = StubEmbedder(
        {
            "first": [1.0, 0.0],
            "second": [0.9, 0.1],
            "third": [0.0, 1.0],
        }
    )

    matches = build_semantic_edges(graph, embedder, threshold=0.8)

    assert len(matches) == 1
    match = matches[0]
    assert {match.first, match.second} == {first.id, second.id}
    expected = 0.9 / np.sqrt(0.82)
    assert match.similarity == pytest.approx(expected)
    assert graph.has_edge(first.id, second.id, EdgeType.SEMANTIC)
    assert graph.has_edge(second.id, first.id, EdgeType.SEMANTIC)
    assert not graph.has_edge(first.id, third.id, EdgeType.SEMANTIC)
    assert all(event.embedding is not None for event in graph.events())


def test_top_k_keeps_only_the_strongest_pairs():
    graph, first, second, third = make_graph()
    embedder = StubEmbedder(
        {
            "first": [1.0, 0.0],
            "second": [1.0, 0.1],
            "third": [0.0, 1.0],
        }
    )

    matches = build_semantic_edges(graph, embedder, threshold=0.5, top_k=1)

    assert len(matches) == 1
    assert {matches[0].first, matches[0].second} == {first.id, second.id}
    assert not graph.has_edge(first.id, third.id, EdgeType.SEMANTIC)


def test_rebuilding_semantic_edges_is_idempotent():
    graph, _, _, _ = make_graph()
    embedder = StubEmbedder(
        {
            "first": [1.0, 0.0],
            "second": [0.9, 0.1],
            "third": [0.0, 1.0],
        }
    )

    first_build = build_semantic_edges(graph, embedder, threshold=0.8)
    stats_after_first_build = graph.stats()
    second_build = build_semantic_edges(graph, embedder, threshold=0.8)

    assert second_build == first_build
    assert graph.stats() == stats_after_first_build


def test_missing_embeddings_are_computed_and_normalized():
    graph, _, _, _ = make_graph()
    embedder = StubEmbedder(
        {
            "first": [3.0, 4.0],
            "second": [0.9, 0.1],
            "third": [0.0, 1.0],
        }
    )

    build_semantic_edges(graph, embedder, threshold=0.8)

    first = graph.events()[0]
    assert first.embedding is not None
    assert np.linalg.norm(first.embedding) == pytest.approx(1.0)
    np.testing.assert_allclose(first.embedding, [0.6, 0.8])


def test_missing_embeddings_are_rejected_when_disabled():
    graph, _, _, _ = make_graph()
    embedder = StubEmbedder(
        {
            "first": [1.0, 0.0],
            "second": [0.9, 0.1],
            "third": [0.0, 1.0],
        }
    )

    with pytest.raises(ValueError, match="embedding"):
        build_semantic_edges(graph, embedder, embed_missing=False)


def test_embedding_dimension_mismatch_is_rejected():
    graph = MemoryGraph()
    graph.add_event("first", timestamp=1, embedding=[1.0, 0.0])
    graph.add_event("second", timestamp=2)
    embedder = StubEmbedder({"second": [1.0, 0.0, 0.0]})

    with pytest.raises(ValueError, match="dimension"):
        build_semantic_edges(graph, embedder)


def test_single_event_is_embedded_but_has_no_edges():
    graph = MemoryGraph()
    event = graph.add_event("only", timestamp=1)
    embedder = StubEmbedder({"only": [1.0, 0.0]})

    matches = build_semantic_edges(graph, embedder)

    assert matches == []
    assert event.embedding is not None


def test_invalid_threshold_and_top_k_are_rejected():
    graph, _, _, _ = make_graph()
    embedder = StubEmbedder(
        {
            "first": [1.0, 0.0],
            "second": [0.9, 0.1],
            "third": [0.0, 1.0],
        }
    )

    with pytest.raises(ValueError, match="threshold"):
        build_semantic_edges(graph, embedder, threshold=0.0)
    with pytest.raises(ValueError, match="top_k"):
        build_semantic_edges(graph, embedder, top_k=0)
