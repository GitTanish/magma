"""Central configuration for MAGMA components.

Holds defaults for embeddings, OpenAI-compatible LLM providers (Groq, NVIDIA NIM,
or local servers such as LiquidAI LFM3), semantic edge construction, and
intent-conditioned graph traversal. Validates all numeric bounds on construction.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from dotenv import load_dotenv

from magma.graph import EdgeType


# Calibrated structural alignment priors phi(edge_type, intent) in [0.0, 1.0].
# Kept normalized in [0, 1] rather than raw paper Table 6 values (2.5-6.0) so
# exp(lambda_1 * phi + lambda_2 * sim) avoids numerical overflow during beam search.
DEFAULT_INTENT_PRIORS: dict[str, dict[EdgeType, float]] = {
    "WHY": {
        EdgeType.CAUSAL: 1.0,
        EdgeType.TEMPORAL: 0.4,
        EdgeType.SEMANTIC: 0.3,
        EdgeType.ENTITY: 0.3,
    },
    "WHEN": {
        EdgeType.TEMPORAL: 1.0,
        EdgeType.ENTITY: 0.4,
        EdgeType.CAUSAL: 0.3,
        EdgeType.SEMANTIC: 0.2,
    },
    "ENTITY": {
        EdgeType.ENTITY: 1.0,
        EdgeType.SEMANTIC: 0.5,
        EdgeType.TEMPORAL: 0.3,
        EdgeType.CAUSAL: 0.3,
    },
}


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """Configuration for dense vector encoding (local sentence-transformers or NIM)."""

    backend: str = "sentence-transformers"
    model_name: str = "all-MiniLM-L6-v2"
    dimension: int = 384
    normalize: bool = True
    base_url: str | None = None
    api_key: str | None = None
    input_type: str | None = None  # NIM asymmetric models: "passage" or "query"

    def __post_init__(self) -> None:
        if not self.backend.strip():
            raise ValueError("embedding backend must be non-empty")
        if not self.model_name.strip():
            raise ValueError("embedding model_name must be non-empty")
        if self.dimension <= 0:
            raise ValueError(f"embedding dimension must be > 0, got {self.dimension}")

    @classmethod
    def nim(
        cls,
        api_key: str | None = None,
        model_name: str = "nvidia/nemotron-3.5-embed-1b",
        dimension: int = 1024,
        input_type: str = "passage",
    ) -> EmbeddingConfig:
        """Preset for NVIDIA NIM NeMo Retriever embedding endpoints."""
        return cls(
            backend="openai-compatible",
            model_name=model_name,
            dimension=dimension,
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=api_key or os.getenv("NVIDIA_API_KEY"),
            input_type=input_type,
        )


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Configuration for OpenAI-compatible LLM endpoints (Groq, NIM, or local)."""

    provider: str = "groq"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key: str | None = None
    model: str = "openai/gpt-oss-120b"
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("LLM provider must be non-empty")
        if not self.base_url.strip():
            raise ValueError("LLM base_url must be non-empty")
        if not self.model.strip():
            raise ValueError("LLM model must be non-empty")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError("LLM temperature must be finite and >= 0.0")
        if self.max_tokens <= 0:
            raise ValueError("LLM max_tokens must be > 0")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0.0:
            raise ValueError("LLM timeout_seconds must be finite and > 0.0")

    @classmethod
    def groq(
        cls,
        api_key: str | None = None,
        model: str = "openai/gpt-oss-120b",
        *,
        fast: bool = False,
    ) -> LLMConfig:
        """Preset for GroqCloud (openai/gpt-oss-120b or openai/gpt-oss-20b)."""
        chosen = "openai/gpt-oss-20b" if fast else model
        return cls(
            provider="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key or os.getenv("GROQ_API_KEY"),
            model=chosen,
        )

    @classmethod
    def nim(
        cls,
        api_key: str | None = None,
        model: str = "nvidia/nemotron-3.5-lightning-30b-a3b",
    ) -> LLMConfig:
        """Preset for NVIDIA NIM API endpoints."""
        return cls(
            provider="nim",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=api_key or os.getenv("NVIDIA_API_KEY"),
            model=model,
        )

    @classmethod
    def sarvam(
        cls,
        api_key: str | None = None,
        model: str = "deepseekv4.1-flash-1017",
    ) -> LLMConfig:
        """Preset for Sarvam (api.sarvam.ai/v2, OpenAI-compatible).

        Default model is Sarvam's DeepSeek-V4.1 flash tier: cheapest usable
        tier on their /v2/models list that kept full extraction coverage in
        testing (gemma4 dropped refs; glm tiers excluded by preference).
        """
        return cls(
            provider="sarvam",
            base_url="https://api.sarvam.ai/v2",
            api_key=api_key or os.getenv("SARVAM_API_KEY"),
            model=model,
            timeout_seconds=120.0,
        )

    @classmethod
    def local_lfm3(
        cls,
        base_url: str = "http://localhost:8000/v1",
        model: str = "LiquidAI/LFM3-1.7B",
        max_tokens: int = 2048,
    ) -> LLMConfig:
        """Preset for local LiquidAI LFM3 served via llama.cpp, vLLM, or llmd.

        Uses higher max_tokens (2048) by default to accommodate LFM3's native
        thinking trace alongside structured JSON extraction.
        """
        return cls(
            provider="local",
            base_url=base_url,
            api_key="not-needed",
            model=model,
            max_tokens=max_tokens,
        )

    @classmethod
    def lmstudio(
        cls,
        base_url: str = "http://localhost:1234/v1",
        model: str = "lfm3-1.7b",
        max_tokens: int = 2048,
    ) -> LLMConfig:
        """Preset for LM Studio's local OpenAI-compatible server."""
        return cls(
            provider="lmstudio",
            base_url=base_url,
            api_key="not-needed",
            model=model,
            max_tokens=max_tokens,
        )


@dataclass(frozen=True, slots=True)
class SemanticConfig:
    """Thresholds for constructing bidirectional semantic similarity edges."""

    similarity_threshold: float = 0.65
    top_k_neighbors: int = 10

    def __post_init__(self) -> None:
        # Must be > 0.0 so edge weights strictly satisfy MemoryGraph's (0, 1] invariant
        if (
            not math.isfinite(self.similarity_threshold)
            or self.similarity_threshold <= 0.0
            or self.similarity_threshold > 1.0
        ):
            raise ValueError(
                f"similarity_threshold must be in (0, 1], got {self.similarity_threshold}"
            )
        if self.top_k_neighbors <= 0:
            raise ValueError("top_k_neighbors must be > 0")


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Parameters governing RRF anchor fusion and intent-guided beam traversal."""

    rrf_k: int = 60
    # Decompose-measured on LoCoMo conv0 (2026-12-30): 10 anchors / 15 context
    # nodes cap beam recall (.52 single-hop); 30/50 raises it to .71. Budget
    # 200 vs 1000 made no difference, so the lever is width, not budget.
    anchor_top_k: int = 30
    max_depth: int = 5
    traversal_budget: int = 200
    beam_width: int = 16
    gamma: float = 0.85  # Hop decay factor in (0, 1]
    lambda_1: float = 1.0  # Structural alignment weight phi(type(e_ij), T_q)
    lambda_2: float = 1.0  # Query semantic similarity weight sim(n_j, q)
    max_context_nodes: int = 50
    intent_priors: Mapping[str, Mapping[EdgeType, float]] = field(
        default_factory=lambda: {
            intent: dict(weights) for intent, weights in DEFAULT_INTENT_PRIORS.items()
        }
    )

    def __post_init__(self) -> None:
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be > 0")
        if self.anchor_top_k <= 0:
            raise ValueError("anchor_top_k must be > 0")
        if self.max_depth <= 0:
            raise ValueError("max_depth must be > 0")
        if self.traversal_budget <= 0:
            raise ValueError("traversal_budget must be > 0")
        if self.beam_width <= 0:
            raise ValueError("beam_width must be > 0")
        if not math.isfinite(self.gamma) or self.gamma <= 0.0 or self.gamma > 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")
        if not math.isfinite(self.lambda_1) or self.lambda_1 < 0.0:
            raise ValueError("lambda_1 must be finite and >= 0.0")
        if not math.isfinite(self.lambda_2) or self.lambda_2 < 0.0:
            raise ValueError("lambda_2 must be finite and >= 0.0")
        if self.max_context_nodes <= 0:
            raise ValueError("max_context_nodes must be > 0")

        for intent in ("WHY", "WHEN", "ENTITY"):
            if intent not in self.intent_priors:
                raise ValueError(f"intent_priors missing required intent {intent!r}")
            priors = self.intent_priors[intent]
            for edge_type in EdgeType:
                if edge_type not in priors:
                    raise ValueError(
                        f"intent_priors[{intent!r}] missing edge type {edge_type.value!r}"
                    )
                val = float(priors[edge_type])
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"prior for ({intent}, {edge_type.value}) must be finite and >= 0.0"
                    )

    def prior_for(self, intent: str, edge_type: EdgeType) -> float:
        """Return calibrated structural prior phi(edge_type, intent)."""
        key = intent.strip().upper()
        if key not in self.intent_priors:
            raise KeyError(f"unknown query intent {intent!r}")
        return float(self.intent_priors[key][edge_type])


@dataclass(frozen=True, slots=True)
class MagmaConfig:
    """Top-level configuration container for a MAGMA memory instance."""

    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    consolidation_hops: int = 2

    def __post_init__(self) -> None:
        if self.consolidation_hops <= 0:
            raise ValueError("consolidation_hops must be > 0")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> MagmaConfig:
        """Build configuration from environment variables with provider presets."""
        if env is None:
            load_dotenv()
            source = os.environ
        else:
            source = env
        provider = source.get("MAGMA_LLM_PROVIDER", "groq").strip().lower()

        if provider == "nim":
            default_base = "https://integrate.api.nvidia.com/v1"
            default_model = "nvidia/nemotron-3.5-lightning-30b-a3b"
            api_key = source.get("MAGMA_LLM_API_KEY") or source.get("NVIDIA_API_KEY")
            default_max_tokens = "1024"
        elif provider == "lmstudio":
            default_base = "http://localhost:1234/v1"
            default_model = "lfm3-1.7b"
            api_key = source.get("MAGMA_LLM_API_KEY") or "not-needed"
            default_max_tokens = "2048"
        elif provider in ("local", "lfm3"):
            default_base = "http://localhost:8000/v1"
            default_model = "LiquidAI/LFM3-1.7B"
            api_key = source.get("MAGMA_LLM_API_KEY") or "not-needed"
            default_max_tokens = "2048"
        else:
            default_base = "https://api.groq.com/openai/v1"
            default_model = "openai/gpt-oss-120b"
            api_key = (
                source.get("MAGMA_LLM_API_KEY")
                or source.get("GROQ_API_KEY")
                or source.get("OPENAI_API_KEY")
            )
            default_max_tokens = "1024"

        embedding = EmbeddingConfig(
            backend=source.get("MAGMA_EMBED_BACKEND", "sentence-transformers"),
            model_name=source.get("MAGMA_EMBED_MODEL", "all-MiniLM-L6-v2"),
            dimension=int(source.get("MAGMA_EMBED_DIM", "384")),
            base_url=source.get("MAGMA_EMBED_BASE_URL"),
            api_key=source.get("MAGMA_EMBED_API_KEY") or source.get("NVIDIA_API_KEY"),
            input_type=source.get("MAGMA_EMBED_INPUT_TYPE") or None,
        )
        llm = LLMConfig(
            provider=provider,
            base_url=source.get("MAGMA_LLM_BASE_URL", default_base),
            api_key=api_key,
            model=source.get("MAGMA_LLM_MODEL", default_model),
            temperature=float(source.get("MAGMA_LLM_TEMPERATURE", "0.0")),
            max_tokens=int(source.get("MAGMA_LLM_MAX_TOKENS", default_max_tokens)),
        )
        semantic = SemanticConfig(
            similarity_threshold=float(source.get("MAGMA_SEMANTIC_THRESHOLD", "0.65")),
            top_k_neighbors=int(source.get("MAGMA_SEMANTIC_TOP_K", "10")),
        )
        retrieval = RetrievalConfig(
            rrf_k=int(source.get("MAGMA_RRF_K", "60")),
            max_depth=int(source.get("MAGMA_MAX_DEPTH", "5")),
            traversal_budget=int(source.get("MAGMA_TRAVERSAL_BUDGET", "200")),
            gamma=float(source.get("MAGMA_GAMMA", "0.85")),
            lambda_1=float(source.get("MAGMA_LAMBDA_1", "1.0")),
            lambda_2=float(source.get("MAGMA_LAMBDA_2", "1.0")),
        )
        return cls(
            embedding=embedding,
            llm=llm,
            semantic=semantic,
            retrieval=retrieval,
            consolidation_hops=int(source.get("MAGMA_CONSOLIDATION_HOPS", "2")),
        )
