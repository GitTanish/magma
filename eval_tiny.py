#!/usr/bin/env python3
"""Run the tiny synthetic eval suite end-to-end.

Offline mode (default): HashEmbedder + heuristic extraction + extractive
answers. This proves the harness wiring only — its scores are NOT benchmark
results. With ``--llm`` (key in environment, see .env.example) the full path
runs: LLM extraction/consolidation, intent-routed beam retrieval, LLM answers,
and optionally an LLM judge (``--judge``; same client, so treat judge scores
as uncalibrated until a human spot-check exists).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from magma.answer import ask
from magma.config import MagmaConfig, RetrievalConfig
from magma.embed import HashEmbedder
from magma.eval import EvalCase, LLMJudge, run_eval
from magma.graph import MemoryGraph
from magma.ingest import consolidate, ingest_session
from magma.retrieve import beam_search
from magma.semantic import build_semantic_edges

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "tiny.json"


def build_graph(llm=None) -> MemoryGraph:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    graph = MemoryGraph()
    embedder = HashEmbedder(dimension=384)
    for session in data["sessions"]:
        ingest_session(
            graph,
            embedder,
            session["utterances"],
            timestamp=session["timestamp"],
            llm=llm,
        )
    build_semantic_edges(graph, embedder, threshold=0.65, top_k=10)
    if llm is not None:
        consolidate(graph, llm)
    return graph


def load_cases() -> list[EvalCase]:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    return [
        EvalCase(
            question=item["question"],
            answer=item["answer"],
            category=item["category"],
            evidence=tuple(item["evidence"]),
            id=item["id"],
        )
        for item in data["qa"]
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="use the configured LLM (env key required)")
    parser.add_argument("--judge", action="store_true", help="also grade with the LLM judge")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None, help="write full report JSON here")
    args = parser.parse_args()

    llm = None
    config = RetrievalConfig()
    if args.llm:
        from magma.llm import LLMClient

        llm = LLMClient(MagmaConfig.from_env().llm)

    graph = build_graph(llm)
    embedder = HashEmbedder(dimension=384)
    print(f"graph: {graph.stats()}")

    def answer_fn(case: EvalCase):
        if llm is not None:
            result = ask(graph, embedder, llm, case.question, config)
            return result.answer, result.retrieved_refs
        result = beam_search(graph, embedder, case.question, config)
        refs = [
            str(n.attributes.get("ref", n.id))
            for n in result.nodes
            if n.kind.value == "event"
        ][: config.max_context_nodes]
        top_event = next(
            (n for n in result.nodes if n.kind.value == "event"), None
        )
        return (top_event.content if top_event else ""), refs

    judge = LLMJudge(llm) if (args.judge and llm is not None) else None
    report = run_eval(load_cases(), answer_fn, judge=judge, trials=args.trials)

    for trial in report["trials"]:
        print(
            f"{trial['case']} [{trial['category']}] f1={trial['f1']:.2f} "
            f"recall={trial['evidence_recall']:.2f} pred={trial['prediction'][:70]!r}"
        )
    print(json.dumps(report["summary"], indent=2))
    print(f"pass^k (k={args.trials}): {report['pass_hat_k']:.3f}")
    if llm is None:
        print("OFFLINE SMOKE MODE: extractive answers + hash embeddings. Not a benchmark result.")

    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
