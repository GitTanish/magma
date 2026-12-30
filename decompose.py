#!/usr/bin/env python3
"""Stage-wise decomposition for LoCoMo: measure each pipeline stage separately.

    A extraction  -> events/utterance, session failures (LLM calls cached)
    B graph       -> node/edge counts per type
    C anchors     -> evidence recall of the RRF anchor set
    D beam        -> evidence recall of the linearized context events
    E answering   -> (--answer) F1 with retrieved context vs oracle context

The dominant loss stage is the one to fix; rerun (extraction cache makes
re-measurement cheap) and compare. Writes outputs/decomp_conv{N}.json.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from magma.answer import answer_question, linearize
from magma.config import MagmaConfig, RetrievalConfig
from magma.eval import CATEGORY_CODES, evidence_recall, score_answer
from magma.extract import ExtractedEvent, extract_events, extract_session
from magma.graph import MemoryGraph
from magma.ingest import ingest_events
from magma.retrieve import beam_search, find_anchors
from magma.semantic import build_semantic_edges

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "locomo10.json"
OUT = ROOT / "outputs"


def parse_session_ts(raw: str, fallback: float) -> float:
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %B %Y", "%d %B, %Y", "%d %B %Y"):
        try:
            dt = datetime.strptime(raw.strip(), fmt).replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    return fallback


def sessions_of(conv: dict) -> list[tuple[float, list[dict]]]:
    c = conv["conversation"]
    keys = sorted(
        (k for k in c if re.fullmatch(r"session_\d+", k)),
        key=lambda k: int(k.split("_")[1]),
    )
    out = []
    fallback = 1672531200.0  # 2023-01-01
    for i, key in enumerate(keys, start=1):
        ts = parse_session_ts(c.get(f"session_{i}_date_time", ""), fallback)
        fallback = ts + 7 * 86400
        out.append((ts, c[key]))
    return out


def load_extraction(conv_idx: int, conv: dict, llm, refresh: bool) -> tuple[dict, dict]:
    cache_path = OUT / f"decomp_cache_conv{conv_idx}.json"
    if cache_path.exists() and not refresh:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        extracted = {
            ref: [ExtractedEvent(e["content"], tuple(e["entities"])) for e in events]
            for ref, events in raw["extraction"].items()
        }
        return extracted, {"cache_hits": len(extracted), **raw["stats"]}

    OUT.mkdir(exist_ok=True)
    extracted: dict[str, list[ExtractedEvent]] = {}
    failures = 0
    for number, (ts, utterances) in enumerate(sessions_of(conv), start=1):
        try:
            extracted.update(extract_session(utterances, llm=llm))
        except Exception as exc:  # noqa: BLE001 - stage metric, then fallback
            failures += 1
            print(f"  session {number}: extraction failed ({exc}); heuristic fallback")
            for u in utterances:
                ev = extract_events(u["text"], speaker=u.get("speaker"))
                extracted[u["dia_id"]] = ev
        print(f"  session {number}: {len(utterances)} utterances extracted")
    stats = {"session_failures": failures}
    n_sessions = len(sessions_of(conv))
    if failures >= n_sessions:
        # Never overwrite a good cache with all-heuristic fallback data
        # (happened 2026-12-27 when the Groq daily quota ran out mid-refresh).
        if cache_path.exists():
            print(f"  extraction totally failed; keeping previous cache {cache_path}")
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            return (
                {
                    ref: [ExtractedEvent(e["content"], tuple(e["entities"])) for e in evs]
                    for ref, evs in raw["extraction"].items()
                },
                {**raw["stats"], "refresh_failures": failures},
            )
    cache_path.write_text(
        json.dumps(
            {
                "extraction": {
                    ref: [{"content": e.content, "entities": list(e.entities)} for e in evs]
                    for ref, evs in extracted.items()
                },
                "stats": stats,
            }
        ),
        encoding="utf-8",
    )
    return extracted, stats


def build_embedder(kind: str):
    from magma.config import EmbeddingConfig
    from magma.embed import HashEmbedder, build_embedder

    if kind == "hash":
        return HashEmbedder(dimension=384)
    if kind == "nim":
        return build_embedder(EmbeddingConfig.nim(dimension=384, input_type="passage"))
    return build_embedder(EmbeddingConfig())  # sentence-transformers per .env


def build_graph(conv: dict, extracted: dict, embedder) -> MemoryGraph:
    graph = MemoryGraph()
    for ts, utterances in sessions_of(conv):
        events = [e for u in utterances for e in extracted.get(u["dia_id"], [])]
        vectors = embedder.embed_batch([e.content for e in events]) if events else []
        ingest_events(
            graph,
            embedder,
            extracted,
            utterances,
            timestamp=ts,
            vectors=list(vectors),
        )
    build_semantic_edges(graph, embedder, threshold=0.65, top_k=10)
    return graph


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conv", type=int, default=0)
    parser.add_argument("--embedder", choices=("hash", "nim", "st"), default="nim")
    parser.add_argument("--answer", action="store_true", help="also grade answers (retrieved vs oracle context)")
    parser.add_argument("--refresh", action="store_true", help="redo cached extraction")
    parser.add_argument("--llm", choices=("groq", "nim", "sarvam"), default="groq")
    parser.add_argument("--limit-qa", type=int, default=0, help="0 = all questions")
    parser.add_argument("--anchor-top-k", type=int, default=30)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--context-nodes", type=int, default=50)
    args = parser.parse_args()

    from magma.config import LLMConfig
    from magma.llm import LLMClient

    config = MagmaConfig.from_env()
    if args.llm == "sarvam":
        import os

        sarvam_key = os.getenv("SARVAM_API_KEY")
        if not sarvam_key:
            mag_env = ROOT.parent / "MAG" / ".env"
            if mag_env.exists():
                for line in mag_env.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.strip().startswith("SARVAM_API_KEY="):
                        sarvam_key = line.partition("=")[2].strip().strip('"').strip("'")
        llm = LLMClient(LLMConfig.sarvam(api_key=sarvam_key))
    elif args.llm == "nim":
        llm = LLMClient(LLMConfig.nim())
    else:
        llm = LLMClient(config.llm)
    embedder = build_embedder(args.embedder)
    retrieval = RetrievalConfig(
        anchor_top_k=args.anchor_top_k,
        traversal_budget=args.budget,
        max_depth=args.max_depth,
        max_context_nodes=args.context_nodes,
    )

    data = json.loads(DATA.read_text(encoding="utf-8"))
    conv = data[args.conv]
    qas = conv["qa"][: args.limit_qa] if args.limit_qa else conv["qa"]

    print(f"== Stage A: extraction (conv {args.conv}) ==")
    extracted, ext_stats = load_extraction(args.conv, conv, llm, args.refresh)
    all_utts = [u for _, us in sessions_of(conv) for u in us]
    n_events = sum(len(v) for v in extracted.values())
    stage_a = {
        **ext_stats,
        "utterances": len(all_utts),
        "events": n_events,
        "events_per_utterance": n_events / max(1, len(all_utts)),
        "utterances_with_events": sum(1 for v in extracted.values() if v),
    }
    print(stage_a)

    print("== Stage B: graph ==")
    graph = build_graph(conv, extracted, embedder)
    stage_b = graph.stats()
    print(stage_b)
    ref_to_node_events = {}
    for node in graph.events():
        ref_to_node_events.setdefault(node.attributes.get("ref"), []).append(node)

    print("== Stages C/D: anchors -> beam ==")
    per_cat: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    utterances_by_ref = {u["dia_id"]: u for u in all_utts}

    for idx, qa in enumerate(qas):
        category = CATEGORY_CODES[qa["category"]]
        gold = list(qa.get("evidence") or [])
        if gold:
            anchors = find_anchors(graph, embedder, qa["question"], retrieval)
            anchor_refs = [graph.get(a).attributes.get("ref") for a in anchors]
            per_cat[category]["anchor_recall"].append(evidence_recall(anchor_refs, gold))

            result = beam_search(graph, embedder, qa["question"], retrieval)
            context_refs = [
                n.attributes.get("ref")
                for n in result.nodes
                if n.kind.value == "event"
            ][: retrieval.max_context_nodes]
            per_cat[category]["beam_recall"].append(evidence_recall(context_refs, gold))
        else:
            per_cat[category]["anchor_recall"].append(1.0)
            per_cat[category]["beam_recall"].append(1.0)

        if args.answer:
            result = beam_search(graph, embedder, qa["question"], retrieval)
            ctx_events = [
                n for n in result.nodes if n.kind.value == "event"
            ][: retrieval.max_context_nodes]
            retrieved_ctx = linearize(ctx_events)
            gold_answer = qa["answer"] if isinstance(qa["answer"], str) else ", ".join(qa["answer"])
            pred = answer_question(llm, qa["question"], retrieved_ctx)
            per_cat[category]["f1_retrieved"].append(score_answer(pred, gold_answer, category))

            oracle_nodes = []
            for ref in gold:
                oracle_nodes.extend(ref_to_node_events.get(ref, []))
            if not oracle_nodes and gold:
                # fall back to raw utterances via synthetic nodes is overkill; skip oracle
                pass
            else:
                oracle_ctx = linearize(oracle_nodes) if oracle_nodes else retrieved_ctx
                pred_o = answer_question(llm, qa["question"], oracle_ctx)
                per_cat[category]["f1_oracle"].append(score_answer(pred_o, gold_answer, category))
        if (idx + 1) % 25 == 0:
            print(f"  {idx + 1}/{len(qas)} questions staged")

    print(f"\n{'category':<14} {'n':>4} {'anchor_R':>9} {'beam_R':>8} {'F1_retr':>8} {'F1_oracle':>9}")
    summary = {}
    for category in sorted(per_cat):
        row = {
            key: (sum(vals) / len(vals) if vals else None)
            for key, vals in per_cat[category].items()
        }
        row["n"] = len(per_cat[category]["anchor_recall"])
        summary[category] = row
        print(
            f"{category:<14} {row['n']:>4} "
            f"{row.get('anchor_recall') or 0:>9.3f} {row.get('beam_recall') or 0:>8.3f} "
            f"{row['f1_retrieved'] if row.get('f1_retrieved') is not None else float('nan'):>8.3f} "
            f"{row['f1_oracle'] if row.get('f1_oracle') is not None else float('nan'):>9.3f}"
        )

    OUT.mkdir(exist_ok=True)
    report = {
        "conv": args.conv,
        "embedder": args.embedder,
        "anchor_top_k": args.anchor_top_k,
        "budget": args.budget,
        "max_depth": args.max_depth,
        "stage_a": stage_a,
        "stage_b": stage_b,
        "per_category": summary,
    }
    out_path = OUT / f"decomp_conv{args.conv}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
