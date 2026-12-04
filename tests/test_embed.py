import numpy as np
import pytest

from magma.config import EmbeddingConfig
from magma.embed import Embedder, HashEmbedder, build_embedder
from magma.graph import MemoryGraph


def test_hash_embedder_satisfies_protocol_and_graph_invariants() -> None:
    embedder = build_embedder(EmbeddingConfig(backend="hash", dimension=64))
    assert isinstance(embedder, Embedder)

    vec = embedder.embed("Deployed MAGMA graph store")
    assert vec.shape == (64,)
    assert vec.dtype == np.float32
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)

    # Confirm vector passes MemoryGraph node validation directly
    graph = MemoryGraph()
    node = graph.append_event(
        "Deployed MAGMA graph store", timestamp=1.0, embedding=vec
    )
    assert node.embedding is not None
    assert node.embedding.shape == (64,)


def test_hash_embedder_similarity_ordering_and_determinism() -> None:
    embedder = HashEmbedder(dimension=256)
    v1 = embedder.embed("Heavy rain flooded the street")
    v2 = embedder.embed("Rain flooded the main street")
    v3 = embedder.embed("Compiled CUDA kernels for transformer inference")

    # Deterministic across calls
    assert np.array_equal(v1, embedder.embed("Heavy rain flooded the street"))
    # Related sentences score higher cosine similarity than unrelated ones
    assert float(np.dot(v1, v2)) > float(np.dot(v1, v3))


def test_embed_batch_empty_and_unsupported_backend() -> None:
    embedder = HashEmbedder(dimension=32)
    empty = embedder.embed_batch([])
    assert empty.shape == (0, 32)
    assert empty.dtype == np.float32

    with pytest.raises(ValueError):
        build_embedder(EmbeddingConfig(backend="unknown-backend"))
