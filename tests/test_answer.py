"""Tests for context linearization and the end-to-end QA function."""

from __future__ import annotations

import re

from magma import MemoryGraph
from magma.answer import answer_question, ask, linearize
from magma.config import RetrievalConfig
from magma.embed import HashEmbedder
from magma.ingest import ingest_session


class StubLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[tuple[str, str | None]] = []

    def chat(self, prompt: str, *, system: str | None = None, **_) -> str:
        self.calls.append((prompt, system))
        return self.response


def build_graph() -> tuple[MemoryGraph, HashEmbedder]:
    graph = MemoryGraph()
    embedder = HashEmbedder(dimension=64)
    ingest_session(
        graph,
        embedder,
        [
            {"ref": "s1u1", "speaker": "Melanie", "text": "Melanie moved to Kyoto in April 2022."},
            {"ref": "s1u2", "speaker": "Melanie", "text": "Melanie plays violin in an orchestra."},
        ],
        timestamp=1_672_876_800,
    )
    return graph, embedder


def test_linearize_format_and_chronological_order():
    graph, _ = build_graph()
    nodes = list(reversed(graph.events()))  # input order must not matter

    context = linearize(nodes)

    lines = context.splitlines()
    assert lines[0].endswith("<ref:s1u1>")
    assert lines[1].endswith("<ref:s1u2>")
    assert re.match(r"<t:\d{4}-\d{2}-\d{2}> ", lines[0])
    assert "Kyoto" in lines[0]


def test_answer_question_instructs_abstention():
    llm = StubLLM("Not mentioned in the conversation.")

    answer = answer_question(llm, "When did her brother visit?", "<t:2023-01-05> x <ref:s1u1>")

    assert answer == "Not mentioned in the conversation."
    _prompt, system = llm.calls[0]
    assert "Not mentioned" in (system or "")


def test_ask_end_to_end_offline():
    graph, embedder = build_graph()
    llm = StubLLM("violin")

    result = ask(graph, embedder, llm, "What instrument does Melanie play?", RetrievalConfig())

    assert result.answer == "violin"
    assert result.intent == "ENTITY"
    assert "s1u2" in result.retrieved_refs
    assert "<ref:s1u2>" in result.context
