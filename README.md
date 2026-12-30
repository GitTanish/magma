# MAGMA

**A multi-graph memory architecture for long-horizon agents.**

Independent implementation of *MAGMA: A Multi-Graph based Agentic Memory Architecture for AI Agents* (Jiang et al., ACL 2026).

**Status:** graph store, extraction, ingestion, consolidation, embeddings, semantic edges, intent-routed beam retrieval, QA, provider configuration, and evaluation graders implemented. LoCoMo-scale evaluation planned.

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
| 1 | Receive an event | **Implemented** (`ingest_session`, `magma/ingest.py`) |
| 2 | Segment the event | Planned (LLM extraction splits facts; heuristic mode keeps the whole utterance) |
| 3 | Embed the event | **Implemented** |
| 4 | Append the event node | **Implemented** |
| 5 | Add the temporal edge from the previous event | **Implemented** |
| 6 | Update vector and keyword indexes | Planned (semantic edge building is implemented; no vector/keyword index yet) |

### Slow path

Consolidation. Runs after ingestion.

| Step | Action | Status |
|---|---|---|
| 1 | Inspect the event's 2-hop neighborhood | Planned (consolidation currently lists all events in one call) |
| 2 | Infer causal candidates with an LLM | **Implemented** |
| 3 | Infer entity mentions | **Implemented** (LLM extraction; heuristic proper-noun fallback) |
| 4 | Validate candidates | **Implemented** (ids exist, distinct events, confidence threshold) |
| 5 | Write causal and entity edges with provenance | **Implemented** |

A query issued after ingestion may see a partially consolidated graph. `consolidate_now()` is planned for tests and demos.

## 7. Read path

All steps are **Implemented** (`magma/retrieve.py`, `magma/answer.py`) except step 3: relative expressions ("last spring") are not resolved — only explicit month+year mentions produce a time range.

1. Receive the query. **Implemented**
2. Classify intent as `WHY`, `WHEN`, or `ENTITY` (LLM router with heuristic fallback; neutral `SEMANTIC` default). **Implemented**
3. Parse relative time expressions into absolute intervals. Partial: explicit month+year only.
4. Retrieve anchors with vector search, keyword search, and time filters. **Implemented**
5. Fuse ranked lists with Reciprocal Rank Fusion, `k = 60`. **Implemented**
6. Expand a beam over the four relations. **Implemented**
7. Score transitions with the intent-conditioned structural prior. **Implemented**
8. Linearize retrieved nodes as `<t:timestamp> content <ref:id>`. **Implemented**
9. Answer using only the linearized context. **Implemented**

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
| Event extraction | **Implemented** | `magma/extract.py`, `tests/test_extract.py` |
| Fast-path ingestion | **Implemented** | `magma/ingest.py`, `tests/test_ingest.py` |
| LLM consolidation (causal links) | **Implemented** | `magma/ingest.py`, `tests/test_ingest.py` |
| Evaluation graders + harness | **Implemented** | `magma/eval.py`, `tests/test_eval.py`, `data/tiny.json` |
| Intent router + RRF anchors + beam search | **Implemented** | `magma/retrieve.py`, `tests/test_retrieve.py` |
| Context linearization + QA | **Implemented** | `magma/answer.py`, `tests/test_answer.py` |
| Tiny-suite end-to-end eval | **Implemented** | `eval_tiny.py` |
| Vector and keyword indexes | Planned | none (anchors computed by scan; no persistent index) |
| Temporal normalization (relative dates) | Partial | explicit month+year only |
| End-to-end QA at benchmark scale | Planned | none |
| Synthetic demo | Planned | none (`eval_tiny.py` prints per-case transcripts) |
| LoCoMo evaluation | Planned | none |
| Ablation harness | Planned | none |

Current test count: **74 passing**.

## 9. Repository layout

Present:

```text
magma/
├── magma/
│   ├── __init__.py
│   ├── answer.py
│   ├── config.py
│   ├── embed.py
│   ├── eval.py
│   ├── extract.py
│   ├── graph.py
│   ├── ingest.py
│   ├── llm.py
│   ├── retrieve.py
│   └── semantic.py
├── data/
│   └── tiny.json
├── eval_tiny.py
├── tests/
│   ├── test_answer.py
│   ├── test_embed.py
│   ├── test_eval.py
│   ├── test_extract.py
│   ├── test_graph.py
│   ├── test_ingest.py
│   ├── test_llm.py
│   ├── test_retrieve.py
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
├── data/               # LoCoMo and LongMemEval sets (gitignored)
├── demo.py             # end-to-end demo
└── eval_locomo.py      # LoCoMo harness
```

## 10. Quickstart

The graph store, configuration loader, embedding backends, semantic edge builder, extraction/ingestion/consolidation, LLM client, retrieval, QA, and evaluation graders are the only runnable components.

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
74 passed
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
3. Consolidation is one batched LLM call over all events, not per-event async jobs and not 2-hop-scoped.
4. Heuristic extraction is weak: month names become entities. LLM extraction is the intended path.
5. Nothing is persisted.
6. There is no benchmark result to report. The tiny suite (12 synthetic cases) saturates: one live run scored 1.0 on every category, which proves wiring, not quality.
7. Provider configuration has no dedicated test module yet; it is exercised by an inline self-check.
8. Unit tests cover the hash embedding backend. The optional `sentence-transformers` and OpenAI-compatible backends are not part of the default test run.
9. LLM unit tests use a stub client. Live provider behaviour (including reasoning-token budgets) is checked manually, not in CI.
10. Eval F1 has no Porter stemming, so scores are not comparable to official LoCoMo F1.
11. The LLM judge is uncalibrated. No human agreement check has been run yet.
12. Relative-date normalization ("last spring", "after the wedding") is not implemented; only explicit month+year is parsed.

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

The tiny suite has been run end-to-end once with a live LLM (Groq `openai/gpt-oss-120b` answering and judging): every category scored 1.0 F1 / 1.0 judge / 1.0 evidence recall. n=12 synthetic cases covering 12 utterances — the suite saturates and discriminates nothing. Treat it as a wiring proof, not a result. No benchmark evaluation (LoCoMo/LongMemEval) has been run.

### Decomposition measurement (conv0 only)

`decompose.py` measures stages separately (extraction → anchors → beam → answer) on cached extraction with the local MiniLM embedder; no API spend. Current graph has **no causal edges** (consolidation not run) and 9/19 sessions fell back to heuristic extraction, so numbers are directional, single-conversation only:

| Category | Anchor recall@30 | Beam recall (50-node context) |
|---|---|---|
| Single-hop | 0.650 | 0.707 |
| Multi-hop | 0.401 | 0.471 |
| Temporal | 0.595 | 0.622 |
| Open-domain | 0.385 | 0.410 |

Measured levers: anchor width 10→30 and context 15→50 nodes raised beam recall substantially (single-hop .52→.71); traversal budget 200→1000 had no effect; hash embedder ≈ MiniLM except multi-hop. Defaults in `RetrievalConfig` were set from this measurement.

### Protocol

Graders, retrieval, and QA are **Implemented** (`magma/eval.py`, `magma/retrieve.py`, `magma/answer.py`).

1. **Deterministic first.** Normalized token F1 (LoCoMo category rules), BLEU-1, and evidence recall run on every trial. The LLM judge is an additional grader, never the only one. The paper's judge ranking and its F1 ranking disagree (MAGMA beats Nemori on judge score, loses on F1) — both are reported, per category and overall.
2. **Adversarial questions are never dropped.** Every category is scored and reported. Adversarial gold answers are empty; correct behaviour is abstention ("not mentioned").
3. **Judge discipline.** Reference-guided CORRECT/PARTIAL/WRONG/UNKNOWN grading at temperature 0. Judge model and prompt version are recorded with every run. Verbosity is explicitly ignored. UNKNOWN scores 0 but is recorded distinctly.
4. **Multiple trials.** Runs support `trials > 1`, reporting mean scores (pass@1) and `pass^k` — the fraction of cases passing on *every* trial — because a memory system must be reliable, not occasionally right.
5. **Transcripts logged.** Every trial records prediction, gold, retrieved evidence, and all grader scores. Failures are read before graders are trusted.
6. **Calibration before optimization.** A human spot-check of judge labels on a sample precedes any judge-based tuning. Uncalibrated judge numbers are treated as untrusted.
7. **Suites.** `data/tiny.json` (12 synthetic cases, all five categories) is the capability smoke suite — run it with `python eval_tiny.py --llm --judge`. LoCoMo (1,986 questions) is the benchmark suite and has not been run.

## 15. Future scope

Explicitly out of the current build. Each item states what "done" means before it can move to Implemented.

| # | Item | Done when | Cost class |
|---|---|---|---|
| 1 | Consolidation in decomposition | `decompose.py` runs causal consolidation and reports the multi-hop delta with vs without causal edges (paper ablation: judge .644 → .700) | Paid (LLM) |
| 2 | Extraction robustness | 0/19 session fallbacks on conv0 with the chosen provider; provider choice (Groq `gpt-oss-120b` vs Sarvam `deepseekv4.1-flash-1017`) measured on events/utterance + downstream recall, not assumed | Paid (LLM) |
| 3 | Answer-stage decomposition | `--answer` reports retrieved-context vs oracle-context F1/judge per category, separating retrieval loss from answering loss | Paid (LLM) |
| 4 | Full LoCoMo run | All 10 conversations / 1,986 questions through `decompose.py` + answer grading; per-category F1, BLEU-1, judge, evidence recall, tokens/query, latency | Paid (LLM) |
| 5 | LongMemEval run | Same harness on LongMemEval histories; per-type accuracy vs full-context baseline | Paid (LLM) |
| 6 | Judge calibration | Human spot-check of ≥30 judge labels; agreement reported before any judge-based tuning | Human time |
| 7 | Ablation harness | Paper Table 4/5 replicas: w/o adaptive policy, w/o causal, w/o temporal, w/o entity, single-graph variants | Mixed |
| 8 | Relative-date normalization | `parse_time_range` resolves "last spring" / "after the wedding" against session timestamps, not explicit month+year only | Free (local) |
| 9 | Entity alias resolution | "Melanie" / "Mel" / "my sister" resolve to one entity at consolidation; false-merge guard for same-name different people | Mixed |
| 10 | Persistent vector/keyword indexes | Anchor search over an index instead of scanning all events (current scan is fine at ≤10³ events, not at 10⁵) | Free (local) |
| 11 | Demo | `demo.py`: build tiny memory, ask questions, print retrieved subgraph + linearized context | Free (offline mode) |

## 16. Citation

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

## 17. License

MIT. See [LICENSE](LICENSE).

This is an independent implementation of the architecture described in the paper. It is not affiliated with or endorsed by the original authors.
