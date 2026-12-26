"""MAGMA: a multi-graph agentic memory architecture."""

from .graph import (
    DuplicateNodeError,
    EdgeType,
    MemoryEdge,
    MemoryGraph,
    MemoryNode,
    NodeKind,
    NodeNotFoundError,
    TemporalOrderError,
)
from .extract import ExtractedEvent, extract_events
from .ingest import consolidate, ingest_session, ingest_text
from .retrieve import beam_search, find_anchors, parse_time_range, route_intent
from .answer import AnswerResult, answer_question, ask, linearize
from .eval import EvalCase, JudgeResult, LLMJudge, run_eval, score_answer, summarize

__all__ = [
    "DuplicateNodeError",
    "EdgeType",
    "MemoryEdge",
    "MemoryGraph",
    "MemoryNode",
    "NodeKind",
    "NodeNotFoundError",
    "TemporalOrderError",
    "ExtractedEvent",
    "extract_events",
    "consolidate",
    "ingest_session",
    "ingest_text",
    "beam_search",
    "find_anchors",
    "parse_time_range",
    "route_intent",
    "AnswerResult",
    "answer_question",
    "ask",
    "linearize",
    "EvalCase",
    "JudgeResult",
    "LLMJudge",
    "run_eval",
    "score_answer",
    "summarize",
]

__version__ = "0.1.0"
