"""Pluggable embedding backends for MAGMA.

All backends implement the ``Embedder`` protocol and return finite, 1-D
``np.float32`` vectors (L2-normalized by default) so cosine similarity reduces
to a dot product and satisfies ``MemoryNode`` invariants.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from magma.config import EmbeddingConfig

_TOKEN_RE = re.compile(r"\w+")


@runtime_checkable
class Embedder(Protocol):
    """Minimal interface required by ingestion, semantic linking, and retrieval."""

    @property
    def dimension(self) -> int: ...

    def embed(self, text: str) -> np.ndarray: ...

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray: ...


def _finalize_vectors(
    vectors: np.ndarray, *, expected_dim: int, normalize: bool
) -> np.ndarray:
    """Validate shape/finiteness and optionally L2-normalize rows."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(
            f"expected embedding matrix of shape (N, {expected_dim}), got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("embedding backend produced non-finite values")

    if normalize:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        # Guard against all-zero vectors so division never produces NaN
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        arr = arr / safe_norms

    return arr.astype(np.float32, copy=False)


class HashEmbedder:
    """Deterministic, zero-dependency bag-of-tokens hash embedder for tests.

    Produces repeatable L2-normalized vectors where texts sharing tokens have
    positive cosine similarity, without loading ML weights or hitting APIs.
    """

    def __init__(self, dimension: int = 384, *, normalize: bool = True) -> None:
        if dimension <= 0:
            raise ValueError(f"dimension must be > 0, got {dimension}")
        self._dimension = dimension
        self._normalize = normalize

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        if isinstance(texts, str):
            raise TypeError("texts must be a sequence of strings, not a single string")
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)

        matrix = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError("embedder inputs must be strings")
            tokens = _TOKEN_RE.findall(text.casefold())
            if not tokens:
                # Fallback to deterministic character-level hash for punctuation/empty input
                tokens = [text]
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self._dimension
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                matrix[row, bucket] += sign
            if not matrix[row].any():
                # Collisions can cancel a row; keep the zero-vector guard meaningful
                matrix[row, 0] = 1.0

        return _finalize_vectors(
            matrix, expected_dim=self._dimension, normalize=self._normalize
        )


class SentenceTransformerEmbedder:
    """Local CPU/GPU embedding backend powered by ``sentence-transformers``."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        *,
        dimension: int = 384,
        normalize: bool = True,
        device: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for SentenceTransformerEmbedder; "
                "install it with `pip install sentence-transformers`"
            ) from exc

        self._model = SentenceTransformer(model_name, device=device)
        actual_dim = self._model.get_sentence_embedding_dimension()
        if actual_dim is not None and actual_dim != dimension:
            raise ValueError(
                f"model {model_name!r} produces {actual_dim}-d vectors, "
                f"but config expects {dimension}"
            )
        self._dimension = dimension
        self._normalize = normalize

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        if isinstance(texts, str):
            raise TypeError("texts must be a sequence of strings, not a single string")
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)
        raw = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
        )
        return _finalize_vectors(
            raw, expected_dim=self._dimension, normalize=self._normalize
        )


class OpenAICompatibleEmbedder:
    """Remote/local HTTP embedding backend (NVIDIA NIM, vLLM, OpenAI-compatible)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None,
        model_name: str,
        dimension: int,
        normalize: bool = True,
        send_dimensions: bool = True,
        input_type: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "openai package is required for OpenAICompatibleEmbedder; "
                "install it with `pip install openai`"
            ) from exc

        self._client = OpenAI(base_url=base_url, api_key=api_key or "not-needed")
        self._model_name = model_name
        self._dimension = dimension
        self._normalize = normalize
        self._send_dimensions = send_dimensions
        self._input_type = input_type

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        if isinstance(texts, str):
            raise TypeError("texts must be a sequence of strings, not a single string")
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)

        kwargs: dict[str, object] = {
            "model": self._model_name,
            "input": list(texts),
        }
        if self._send_dimensions:
            kwargs["dimensions"] = self._dimension
        if self._input_type:
            kwargs["extra_body"] = {"input_type": self._input_type}

        response = self._client.embeddings.create(**kwargs)
        ordered = sorted(response.data, key=lambda item: item.index)
        raw = np.array([item.embedding for item in ordered], dtype=np.float32)
        return _finalize_vectors(
            raw, expected_dim=self._dimension, normalize=self._normalize
        )


def build_embedder(config: EmbeddingConfig) -> Embedder:
    """Construct an Embedder instance from an EmbeddingConfig."""
    backend = config.backend.strip().casefold()
    if backend in ("hash", "mock"):
        return HashEmbedder(dimension=config.dimension, normalize=config.normalize)
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(
            model_name=config.model_name,
            dimension=config.dimension,
            normalize=config.normalize,
        )
    if backend in ("openai-compatible", "nim", "openai"):
        if not config.base_url:
            raise ValueError("base_url is required for openai-compatible embeddings")
        return OpenAICompatibleEmbedder(
            base_url=config.base_url,
            api_key=config.api_key,
            model_name=config.model_name,
            dimension=config.dimension,
            normalize=config.normalize,
            input_type=config.input_type,
        )
    raise ValueError(f"unsupported embedding backend {config.backend!r}")
