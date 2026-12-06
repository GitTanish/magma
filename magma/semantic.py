"""Semantic edge construction from event embeddings.

Similarity is cosine similarity over L2-normalized vectors. Missing embeddings
are computed through the supplied embedder; existing embeddings are normalized
in place before pairwise comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from magma.graph import MemoryGraph, MemoryNode


@dataclass(frozen=True, slots=True)
class SemanticMatch:
    """A symmetric semantic edge selected for insertion."""

    first: str
    second: str
    similarity: float


def build_semantic_edges(
    graph: MemoryGraph,
    embedder: Any,
    *,
    threshold: float = 0.65,
    top_k: int = 10,
    embed_missing: bool = True,
) -> list[SemanticMatch]:
    """Build bidirectional semantic edges for events above ``threshold``.

    Each event keeps at most ``top_k`` strongest neighbours. Edges are written
    with the existing semantic link API, so rebuilding is idempotent.
    """
    if (
        not math.isfinite(threshold)
        or threshold <= 0.0
        or threshold > 1.0
    ):
        raise ValueError(f"threshold must be in (0, 1], got {threshold!r}")
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k!r}")

    events = graph.events()
    if not events:
        return []

    expected_dim = _embedder_dimension(embedder)
    missing = [event for event in events if event.embedding is None]
    if missing and not embed_missing:
        raise ValueError(
            f"event {missing[0].id!r} has no embedding; "
            "pass embed_missing=True or embed it first"
        )

    if missing:
        raw = _encode(embedder, [event.content for event in missing])
        matrix = np.asarray(raw, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(missing):
            raise ValueError(
                "embedder returned an invalid batch shape for missing events"
            )
        if expected_dim is None:
            expected_dim = int(matrix.shape[1])
        if matrix.shape[1] != expected_dim:
            raise ValueError(
                f"embedding dimension {matrix.shape[1]} does not match "
                f"expected {expected_dim}"
            )
        for event, row in zip(missing, matrix):
            event.embedding = _normalize_vector(row, expected_dim)

    if expected_dim is None:
        first_embedding = events[0].embedding
        assert first_embedding is not None
        expected_dim = int(first_embedding.size)

    vectors: list[np.ndarray] = []
    for event in events:
        embedding = _normalize_vector(event.embedding, expected_dim)
        event.embedding = embedding
        vectors.append(embedding)

    if len(events) < 2:
        return []

    matrix = np.vstack(vectors)
    similarities = np.clip(matrix @ matrix.T, -1.0, 1.0)

    candidates: list[list[tuple[float, int]]] = [[] for _ in events]
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            similarity = float(similarities[i, j])
            if similarity < threshold:
                continue
            candidates[i].append((similarity, j))
            candidates[j].append((similarity, i))

    selected: dict[tuple[int, int], float] = {}
    for i, options in enumerate(candidates):
        options.sort(key=lambda item: (-item[0], events[item[1]].id))
        for similarity, j in options[:top_k]:
            pair = (i, j) if i < j else (j, i)
            previous = selected.get(pair)
            if previous is None or similarity > previous:
                selected[pair] = similarity

    ordered = sorted(
        selected.items(),
        key=lambda item: (
            -item[1],
            events[item[0][0]].id,
            events[item[0][1]].id,
        ),
    )

    matches: list[SemanticMatch] = []
    for (i, j), similarity in ordered:
        first = events[i]
        second = events[j]
        graph.link_semantic(first.id, second.id, similarity)
        matches.append(
            SemanticMatch(first=first.id, second=second.id, similarity=similarity)
        )
    return matches


def _embedder_dimension(embedder: Any) -> int | None:
    dimension = getattr(embedder, "dimension", None)
    if dimension is None:
        return None
    dimension = int(dimension)
    if dimension <= 0:
        raise ValueError(f"embedder dimension must be > 0, got {dimension}")
    return dimension


def _encode(embedder: Any, texts: list[str]) -> np.ndarray:
    if hasattr(embedder, "embed_batch"):
        return embedder.embed_batch(texts)
    if hasattr(embedder, "encode"):
        return embedder.encode(texts)
    raise TypeError("embedder must provide embed_batch() or encode()")


def _normalize_vector(
    value: np.ndarray | None, expected_dim: int
) -> np.ndarray:
    if value is None:
        raise ValueError("event is missing an embedding")
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("embedding must be a non-empty 1-D vector")
    if vector.size != expected_dim:
        raise ValueError(
            f"embedding dimension {vector.size} does not match expected "
            f"{expected_dim}"
        )
    if not np.isfinite(vector).all():
        raise ValueError("embedding must contain only finite values")

    norm = float(np.linalg.norm(vector))
    if norm > 0.0:
        vector = vector / norm
    return vector.astype(np.float32, copy=False)
