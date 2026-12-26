"""Context linearization and question answering over retrieved evidence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

from magma.config import RetrievalConfig
from magma.embed import Embedder
from magma.graph import MemoryGraph, MemoryNode, NodeKind
from magma.retrieve import beam_search

_SYSTEM = (
    "Answer the question using only the memory context below. "
    "Reply with a short phrase only — no sentence, no explanation — "
    "using the exact wording from the context where possible. "
    'If the context does not contain the answer, reply exactly: '
    '"Not mentioned in the conversation."'
)


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer: str
    intent: str
    context: str
    retrieved_refs: list[str]


def linearize(nodes: Sequence[MemoryNode]) -> str:
    """Render event nodes chronologically as `<t:date> content <ref:id>`."""
    events = sorted(
        (n for n in nodes if n.kind is NodeKind.EVENT),
        key=lambda n: (n.timestamp, n.id),
    )
    lines = []
    for node in events:
        day = datetime.fromtimestamp(node.timestamp, tz=timezone.utc).strftime("%Y-%m-%d")
        ref = node.attributes.get("ref", node.id)
        lines.append(f"<t:{day}> {node.content} <ref:{ref}>")
    return "\n".join(lines)


def answer_question(llm: Any, question: str, context: str) -> str:
    prompt = f"Memory context:\n{context}\n\nQuestion: {question}"
    return llm.chat(prompt, system=_SYSTEM, temperature=0.0).strip()


def ask(
    graph: MemoryGraph,
    embedder: Embedder,
    llm: Any,
    question: str,
    config: RetrievalConfig,
) -> AnswerResult:
    """Retrieve evidence, linearize it, and answer from context only."""
    result = beam_search(graph, embedder, question, config, llm=llm)
    evidence = [
        node for node in result.nodes if node.kind is NodeKind.EVENT
    ][: config.max_context_nodes]
    context = linearize(evidence)
    answer = answer_question(llm, question, context)
    refs = list(
        dict.fromkeys(
            str(node.attributes.get("ref", node.id))
            for node in evidence
            if node.kind is NodeKind.EVENT
        )
    )
    return AnswerResult(
        answer=answer, intent=result.intent, context=context, retrieved_refs=refs
    )
