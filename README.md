# MAGMA

**A multi-graph memory architecture for long-horizon agents.**

Independent implementation of *MAGMA: A Multi-Graph based Agentic Memory Architecture for AI Agents* (Jiang et al., ACL 2026).

**Status:** graph store, embedding backends, semantic edge construction, LLM client, and provider configuration implemented. Retrieval pipeline planned.

[![Paper](https://img.shields.io/badge/arXiv-2601.03236-b31b1b)](https://arxiv.org/abs/2601.03236)
[![Conference](https://img.shields.io/badge/ACL-2026-blue)](https://aclanthology.org/2026.acl-long.1709/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 0. Reading contract

This README is intentionally literal.

It uses exactly three status words:

| Status | Meaning |
|---|---|
| **Implemented** | Code exists in this repository and is covered by tests. |
| **Planned** | No code exists. The interface may change. |
| **Out of scope** | Deliberately not built. |

A sentence without a status word describes the target architecture. It does not claim that code exists.

Ambiguity is treated as a defect.

## 1. Definition

MAGMA is a memory architecture for long-horizon LLM agents.

It replaces a single flat vector index with:

- one set of memory nodes;
- four typed relations over that set;
- a retrieval policy that selects relations based on query intent.

The central claim:

> The stored graph is query-independent. The retrieval policy is query-dependent.

## 2. Data model

There is one node set. There are two node kinds.

```text
Event  = (id, content, timestamp, embedding, attributes)
Entity = (id, name, attributes)
```

| Field | Event | Entity | Constraint |
|---|---|---|---|
| `id` | required | required | unique, non-empty string |
| `content` | required | required | event text or entity name |
| `timestamp` | required | optional | finite numeric value |
| `embedding` | optional | optional | finite, non-empty 1-D float vector |
| `attributes` | optional | optional | caller-defined dictionary |

Events are observations. Entities are people, places, objects, or other things an event can mention.

## 3. Relations

Four relations share the same node set.

| Relation | Logical direction | Storage | Weight |
|---|---|---|---|
| **Semantic** | symmetric | two directed edges | cosine similarity |
| **Temporal** | earlier → later | one directed edge | bounded score, default `1.0` |
| **Causal** | cause → effect | one directed edge | confidence |
| **Entity** | event ↔ entity | two directed edges | `1.0` |

Causal direction is semantic. It does not have to match temporal direction.

Weights are bounded scores in `(0, 1]`. They are not probabilities.

Forward and backward edge access is **Implemented** in `magma/graph.py`. `out_edges()` and `neighbors()` follow stored direction; `in_edges()` and `in_neighbors()` return predecessors. Edges are ordered by descending weight, then edge type, then the far endpoint id, so traversal is deterministic.

## 4. Invariants

These are enforced by `magma/graph.py`.

1. Node ids are unique.
2. Event nodes require a finite timestamp.
3. A temporal edge requires `source.timestamp < target.timestamp`.
4. `append_event` requires a timestamp greater than the latest event.
5. A rejected write does not mutate the graph.
6. Semantic edges require two distinct event nodes.
7. Causal edges require two distinct event nodes.
8. Entity links require exactly one event node and one entity node.
9. Edge weights are finite and in `(0, 1]`.
10. Entity names are deduplicated by casefolded, whitespace-collapsed exact match.
11. Alias resolution is not implemented. `Melanie`, `Mel`, and `my sister` are three entities.
12. The graph is in memory. Persistence is not implemented.
13. There is no edge deletion API. Semantic rebuilds are additive.

## 5. Architecture

```text
                         ┌──────────────────────┐
                         │        Query         │
                         └──────────┬───────────┘
                                    │
                         ┌──────────▼───────────┐
                         │  Intent router       │
                         │  WHY / WHEN / ENTITY │
                         │  + temporal parser   │
                         └──────────┬───────────┘
                                    │
                         ┌──────────▼───────────┐
                         │  Anchor retrieval    │
                         │  vector + keyword +  │
                         │  time, fused via RRF │
                         └──────────┬───────────┘
                                    │
                         ┌──────────▼───────────┐
                         │  Adaptive traversal  │
                         │  over semantic /     │
                         │  temporal / causal / │
                         │  entity graphs       │
                         └──────────┬───────────┘
                                    │
                         ┌──────────▼───────────┐
                         │  Structure-aware     │
                         │  context linearizer  │
                         └──────────┬───────────┘
                                    │
                            ┌───────▼────────┐
                            │  Answer model  │
                            └────────────────┘
```

Each arrow is a data dependency. It is not a process.

## 6. Write path

The write path has two streams. They have different latency budgets.

### Fast path

Latency-sensitive. Must not block on an LLM.

| Step | Action | Status |
|---|---|---|
| 1 | Receive an event | Planned |
| 2 | Segment the event | Planned |
| 3 | Embed the event | Planned |
| 4 | Append the event node | **Implemented** |
| 5 | Add the temporal edge from the previous event | **Implemented** |
| 6 | Update vector and keyword indexes | Planned |

### Slow path

Consolidation. Runs after ingestion.

| Step | Action | Status |
|---|---|---|
| 1 | Inspect the event's 2-hop neighborhood | Planned |
| 2 | Infer causal candidates with an LLM | Planned |
| 3 | Infer entity mentions with an LLM | Planned |
| 4 | Validate candidates | Planned |
| 5 | Write causal and entity edges with provenance | Planned |

A query issued after ingestion may see a partially consolidated graph. `consolidate_now()` is planned for tests and demos.

## 7. Read path

All steps are **Planned**.

1. Receive the query.
2. Classify intent as `WHY`, `WHEN`, or `ENTITY`.
3. Parse relative time expressions into absolute intervals.
4. Retrieve anchors with vector search, keyword search, and time filters.
5. Fuse ranked lists with Reciprocal Rank Fusion, `k = 60`.
6. Expand a beam over the four relations.
7. Score transitions with the intent-conditioned structural prior.
8. Linearize retrieved nodes as `<t:timestamp> content <ref:id>`.
9. Answer using only the linearized context.

The traversal score follows the paper:

```text
S(n_j | n_i, q) = exp(λ₁ · φ(type(e_ij), T_q) + λ₂ · sim(n_j, q))
score_v         = score_u · γ + S(n_j | n_i, q)
```

Table 6 weights are not used raw. Raw weights between `2.5` and `6.0` inside `exp` are numerically hostile. Calibration is a retrieval-layer concern.

## 8. Status

| Component | Status | Evidence |
|---|---|---|
| Event and entity nodes | **Implemented** | `magma/graph.py` |
| Semantic, temporal, causal, and entity edges | **Implemented** | `magma/graph.py` |
| Temporal order validation | **Implemented** | `tests/test_graph.py` |
| Entity-name deduplication | **Implemented** | `tests/test_graph.py` |
| Weight validation | **Implemented** | `tests/test_graph.py` |
| Provider configuration | **Implemented** | `magma/config.py` (inline self-check; dedicated tests planned) |
| Embedding backends | **Implemented** | `magma/embed.py`, `tests/test_embed.py` |
| LLM client | **Implemented** | `magma/llm.py`, `tests/test_llm.py` |
| Semantic edge construction | **Implemented** | `magma/semantic.py`, `tests/test_semantic.py` |
| Fast-path ingestion | Planned | none |
| Vector and keyword indexes | Planned | none |
| LLM consolidation | Planned | none |
| Intent router | Planned | none |
| Temporal normalization | Planned | none |
| RRF anchor fusion | Planned | none |
| Beam-search traversal | Planned | none |
| Context linearization | Planned | none |
| End-to-end QA | Planned | none |
| Synthetic demo | Planned | none |
| LoCoMo evaluation | Planned | none |
| Ablation harness | Planned | none |

Current test count: **32 passing**.

## 9. Repository layout

Present:

```text
magma/
├── magma/
│   ├── __init__.py
│   ├── config.py
│   ├── embed.py
│   ├── graph.py
│   ├── llm.py
│   └── semantic.py
├── tests/
│   ├── test_embed.py
│   ├── test_graph.py
│   ├── test_llm.py
│   └── test_semantic.py
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

Planned:

```text
magma/
├── magma/
│   ├── extract.py      # structured event extraction
│   ├── ingest.py       # fast path and consolidation
│   ├── retrieve.py     # router, RRF, beam search
│   └── answer.py       # linearization and QA
├── data/               # conversations and evaluation sets
├── demo.py             # end-to-end demo
└── eval_locomo.py      # LoCoMo harness
```

## 10. Quickstart

The graph store, configuration loader, embedding backends, semantic edge builder, and LLM client are the only runnable components.

```bash
git clone https://github.com/GitTanish/magma.git
cd magma

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python -m pytest -q
```

Expected result:

```text
32 passed
```

Configuration is environment-driven; see `.env.example`.

There is no demo yet. `demo.py` is planned. The test suite is the only executable verification.

## 11. Defaults

Defaults are defined in `magma/config.py` and can be overridden with `MAGMA_*` environment variables or the provider presets.

| Component | Default | Status |
|---|---|---|
| LLM providers | Groq `openai/gpt-oss-120b`, NVIDIA NIM `nvidia/nemotron-3.5-lightning-30b-a3b`, local `LiquidAI/LFM3-1.7B`, or LM Studio `lfm3-1.7b` | **Implemented** |
| Embeddings | `all-MiniLM-L6-v2`, 384 dimensions, CPU-friendly; sentence-transformers, hash, and OpenAI-compatible backends | **Implemented** |
| Graph store | NetworkX `MultiDiGraph` | **Implemented** |
| Vector index | NumPy cosine similarity | Planned |
| RRF constant | `k = 60` | Planned |
| Retrieval depth | up to 5 hops | Planned |
| Traversal budget | up to 200 nodes | Planned |

Provider selection:

```bash
MAGMA_LLM_PROVIDER=groq   # groq | nim | local (or lfm3) | lmstudio
MAGMA_LLM_MODEL=openai/gpt-oss-120b
MAGMA_LLM_BASE_URL=https://api.groq.com/openai/v1
MAGMA_LLM_API_KEY=...
```

`MAGMA_LLM_PROVIDER=groq` falls back to `GROQ_API_KEY`; `MAGMA_LLM_PROVIDER=nim` falls back to `NVIDIA_API_KEY`. `MAGMA_LLM_PROVIDER=local` defaults to `http://localhost:8000/v1`, while `MAGMA_LLM_PROVIDER=lmstudio` uses `http://localhost:1234/v1` with `lfm3-1.7b`. Both local presets set `max_tokens` to 2048 for LFM3 thinking traces.

### Embedding backends

`build_embedder()` selects a backend from `EmbeddingConfig`:

```python
from magma.config import EmbeddingConfig
from magma.embed import build_embedder

embedder = build_embedder(EmbeddingConfig(backend="hash", dimension=384))
vector = embedder.embed("Heavy rain flooded the street")

nim = build_embedder(EmbeddingConfig.nim(dimension=384, input_type="passage"))
```

`hash` is deterministic and dependency-free. `sentence-transformers` lazily loads `all-MiniLM-L6-v2` by default. `openai-compatible` works with NVIDIA NIM and local OpenAI-compatible servers; NIM asymmetric models require `input_type="passage"` for documents or `"query"` for search queries.

### Semantic edges

`build_semantic_edges(graph, embedder, threshold=0.65, top_k=10)` embeds missing events, normalizes vectors, and writes bidirectional semantic edges for the strongest neighbours. Rebuilding is idempotent.

### LLM client

`LLMClient(config)` wraps the OpenAI SDK for Groq, NIM, and local servers. `complete(messages)` returns assistant text; `chat(prompt, system=...)` is a one-turn convenience. Empty completions raise `ValueError` — reasoning models that exhaust `max_tokens` on thinking produce no text.

## 12. Design rules

1. **Stable graph, adaptive retrieval.** Causal and entity structure is inferred during consolidation. It is stored independently of any query.
2. **Provenance by construction.** Every linearized node carries a timestamp and reference id.
3. **Validation before mutation.** Illegal writes fail before state changes.
4. **Pluggable backends.** LLM and embedding layers sit behind small interfaces.
5. **No dataset-specific heuristics.** No hardcoded month maps. No per-benchmark entity dictionaries. No regex query classifiers tuned to one dataset.

Rule 5 is a non-goal, not an aspiration.

## 13. Known limitations

1. Entity aliases are unresolved.
2. The graph has no deletion API.
3. Consolidation is not implemented.
4. Retrieval is not implemented.
5. Answer generation is not implemented.
6. Nothing is persisted.
7. There is no benchmark result to report.
8. Provider configuration has no dedicated test module yet; it is exercised by an inline self-check.
9. Unit tests cover the hash embedding backend. The optional `sentence-transformers` and OpenAI-compatible backends are not part of the default test run.
10. LLM unit tests use a stub client. Live provider behaviour (including reasoning-token budgets) is checked manually, not in CI.

## 14. Evaluation plan

Planned benchmarks:

- **LoCoMo** — long multi-session conversations with single-hop, multi-hop, temporal, open-domain, and adversarial questions.
- **LongMemEval** — long interaction histories with information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and preference tracking.

Planned metrics:

- LLM-as-a-judge.
- Token-level F1.
- BLEU-1.
- Retrieval latency.
- Tokens per query.
- Retrieved-node count.

No evaluation has been run. No number in this README is a result.

## 15. Citation

```bibtex
@inproceedings{jiang-etal-2026-magma,
  title     = "{MAGMA}: A Multi-Graph based Agentic Memory Architecture for {AI} Agents",
  author    = "Jiang, Dongming and Li, Yi and Li, Guanpeng and Li, Bingzhe",
  editor    = "Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David",
  booktitle = "Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
  month     = jul,
  year      = "2026",
  address   = "San Diego, California, United States",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/2026.acl-long.1709/",
  doi       = "10.18653/v1/2026.acl-long.1709",
  pages     = "36848--36865"
}
```

## 16. License

MIT. See [LICENSE](LICENSE).

This is an independent implementation of the architecture described in the paper. It is not affiliated with or endorsed by the original authors.
