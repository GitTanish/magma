"""Intent-conditioned retrieval: routing, RRF anchors, beam traversal.

Follows the paper's Algorithm 1 shape with two documented calibrations:
intent priors come from ``RetrievalConfig`` (normalized to [0, 1], not raw
Table 6 weights), and traversal walks edges in both stored directions so a
WHY query anchored at an effect can reach its cause. The neutral fallback
intent is "SEMANTIC" (uniform priors) when no intent pattern matches.
"""

from __future__ import annotations

import calendar
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from magma.config import RetrievalConfig
from magma.embed import Embedder
from magma.eval import normalize_tokens
from magma.graph import EdgeType, MemoryGraph, MemoryNode

_MONTHS = {
    name: index
    for index, name in enumerate(
        [
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december",
        ],
        start=1,
    )
}
_MONTHS.update(
    {name[:3]: number for name, number in list(_MONTHS.items()) if len(name) > 3}
)
_DATE_RE = re.compile(
    r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?\s+(\d{4})\b",
    re.IGNORECASE,
)
_MONTH_ONLY_RE = re.compile(
    r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?\b",
    re.IGNORECASE,
)

_WHY_RE = re.compile(r"\b(why|reason|cause|caused|because|how come)\b", re.I)
_WHEN_RE = re.compile(
    r"\b(when|what (date|day|month|year)|how long ago)\b", re.I
)
_ENTITY_RE = re.compile(r"\b(who|whose|which|where)\b", re.I)
_INTENT_WORD_RE = re.compile(r"\b(WHY|WHEN|ENTITY|SEMANTIC)\b")


def route_intent(query: str, llm: Any | None = None) -> str:
    """Classify query intent heuristically, optionally asking an LLM first."""
    if llm is not None:
        try:
            raw = llm.chat(
                f"Classify this question's intent as WHY, WHEN, ENTITY, or SEMANTIC. "
                f"Reply with one word only.\nQuestion: {query}",
                system="You classify questions by intent.",
                temperature=0.0,
            )
            match = _INTENT_WORD_RE.search(raw.upper())
            if match:
                return match.group(1)
        except Exception:
            pass  # fall through to the deterministic router

    if _WHY_RE.search(query):
        return "WHY"
    if _WHEN_RE.search(query):
        return "WHEN"
    if _ENTITY_RE.search(query) or re.search(r"\bwhat\b.*\b(play|do|have|name)\b", query, re.I):
        return "ENTITY"
    return "SEMANTIC"


def parse_time_range(
    query: str, reference_ts: float | None = None
) -> tuple[float, float] | None:
    """Extract an absolute [start, end) epoch interval from a month mention."""
    match = _DATE_RE.search(query)
    if match:
        month = _MONTHS[match.group(1).casefold()]
        year = int(match.group(2))
    else:
        month_match = _MONTH_ONLY_RE.search(query)
        if not month_match or reference_ts is None:
            return None
        month = _MONTHS[month_match.group(1).casefold()]
        year = time.gmtime(reference_ts).tm_year

    start = calendar.timegm((year, month, 1, 0, 0, 0, 0, 0, 0))
    end_year, end_month = (year + 1, 1) if month == 12 else (year, month + 1)
    end = calendar.timegm((end_year, end_month, 1, 0, 0, 0, 0, 0, 0))
    return float(start), float(end)


@dataclass
class RetrievalResult:
    intent: str
    anchors: list[str]
    nodes: list[MemoryNode]
    scores: dict[str, float]
    paths: dict[str, tuple[str, ...]]


def find_anchors(
    graph: MemoryGraph,
    embedder: Embedder,
    query: str,
    config: RetrievalConfig,
    *,
    time_range: tuple[float, float] | None = None,
) -> list[str]:
    """Fuse vector, keyword, and time rankings with Reciprocal Rank Fusion."""
    events = graph.events()
    if not events:
        return []

    query_vector = _normalize(embedder.embed(query))
    vector_ranked = sorted(
        (
            event.id
            for event in events
            if event.embedding is not None
        ),
        key=lambda nid: (-_cosine(query_vector, graph.get(nid).embedding), nid),
    )

    query_tokens = Counter(_stem(token) for token in normalize_tokens(query))
    keyword_scored = []
    for event in events:
        overlap = sum(
            (query_tokens & Counter(_stem(t) for t in normalize_tokens(event.content))).values()
        )
        if overlap:
            keyword_scored.append((event.id, overlap))
    keyword_ranked = [
        nid for nid, _ in sorted(keyword_scored, key=lambda item: (-item[1], item[0]))
    ]

    time_ranked: list[str] = []
    if time_range is not None:
        start, end = time_range
        center = (start + end) / 2
        time_ranked = sorted(
            (e.id for e in events if e.timestamp >= start and e.timestamp < end),
            key=lambda nid: (abs(graph.get(nid).timestamp - center), nid),
        )

    fused: dict[str, float] = {}
    for ranking in (vector_ranked, keyword_ranked, time_ranked):
        for rank, node_id in enumerate(ranking, start=1):
            fused[node_id] = fused.get(node_id, 0.0) + 1.0 / (config.rrf_k + rank)

    ordered = sorted(fused, key=lambda nid: (-fused[nid], nid))
    return ordered[: config.anchor_top_k]


def beam_search(
    graph: MemoryGraph,
    embedder: Embedder,
    query: str,
    config: RetrievalConfig,
    *,
    intent: str | None = None,
    anchors: list[str] | None = None,
    llm: Any | None = None,
) -> RetrievalResult:
    """Expand a beam over typed edges, biased by intent priors (paper Eq. 5)."""
    intent = (intent or route_intent(query, llm=llm)).upper()
    if anchors is None:
        latest = graph.latest_event
        reference = latest.timestamp if latest else None
        anchors = find_anchors(
            graph,
            embedder,
            query,
            config,
            time_range=parse_time_range(query, reference),
        )

    query_vector = _normalize(embedder.embed(query))
    sims = {
        node.id: (_cosine(query_vector, node.embedding) if node.embedding is not None else 0.0)
        for node in graph.events()
    }
    seed = math.exp(config.lambda_1 + config.lambda_2)
    anchor_order = {node_id: i for i, node_id in enumerate(anchors)}

    best: dict[str, float] = {nid: seed for nid in anchors}
    paths: dict[str, tuple[str, ...]] = {nid: (nid,) for nid in anchors}
    frontier = [(nid, seed, (nid,)) for nid in anchors]
    expansions = 0

    for _depth in range(config.max_depth):
        if not frontier or expansions >= config.traversal_budget:
            break
        candidates: dict[str, tuple[float, tuple[str, ...]]] = {}
        for node_id, score, path in frontier:
            transitions = [(e.target, e.type, e.weight) for e in graph.out_edges(node_id)]
            transitions += [(e.source, e.type, e.weight) for e in graph.in_edges(node_id)]
            for target, edge_type, weight in transitions:
                expansions += 1
                if expansions > config.traversal_budget:
                    break
                if target in path or target in anchor_order:
                    continue  # no cycles; anchors are roots, never re-entered
                prior = _prior(config, intent, edge_type)
                transition = math.exp(
                    config.lambda_1 * prior * weight
                    + config.lambda_2 * sims.get(target, 0.0)
                )
                new_score = score * config.gamma + transition
                if new_score <= best.get(target, -math.inf):
                    continue
                if target not in candidates or new_score > candidates[target][0]:
                    candidates[target] = (new_score, path + (target,))
            if expansions > config.traversal_budget:
                break

        ranked = sorted(
            candidates.items(), key=lambda item: (-item[1][0], item[0])
        )[: config.beam_width]
        frontier = []
        for target, (new_score, path) in ranked:
            best[target] = new_score
            paths[target] = path
            frontier.append((target, new_score, path))

    def rank_key(node_id: str) -> tuple[float, int, str]:
        mean_score = best[node_id] / len(paths[node_id])
        return (-mean_score, anchor_order.get(node_id, len(anchor_order)), node_id)

    ordered_ids = sorted(best, key=rank_key)
    return RetrievalResult(
        intent=intent,
        anchors=list(anchors),
        nodes=[graph.get(nid) for nid in ordered_ids],
        scores={nid: best[nid] / len(paths[nid]) for nid in ordered_ids},
        paths=paths,
    )


def _stem(token: str) -> str:
    # Light suffix strip for keyword matching only (eval F1 stays unstemmed).
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _prior(config: RetrievalConfig, intent: str, edge_type: EdgeType) -> float:
    if intent in config.intent_priors:
        return config.prior_for(intent, edge_type)
    return 0.5


def _normalize(vector: Any) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0 else arr


def _cosine(a: np.ndarray, b: Any) -> float:
    other = _normalize(b)
    if a.shape != other.shape:
        return 0.0
    return float(np.clip(np.dot(a, other), -1.0, 1.0))
