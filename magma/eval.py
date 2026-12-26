"""Evaluation graders and trial harness for MAGMA.

Design (Anthropic's agent-eval guidance + OpenAI's eval best practices,
applied to LoCoMo):

* Deterministic graders first: LoCoMo-style normalized token F1 (multi-part
  for multi-hop, first-alternative gold for open-domain, exact abstention
  phrases for adversarial), BLEU-1, and evidence recall.
* One model grader: reference-guided LLMJudge with CORRECT/PARTIAL/WRONG
  labels (pass/fail-style grading is more reliable than open scores), an
  UNKNOWN escape hatch, and verbosity explicitly ignored. Labels map to
  1 / 0.5 / 0 / 0 — same partial-credit spirit as the paper's judge.
* Every trial is recorded (the transcript); summaries are per-category and
  overall. Multiple trials give pass@1 (mean) and pass^k (all trials pass).

Deviations from the official LoCoMo scorer: no Porter stemming (no NLP
dependency; scores are not directly comparable to official F1) and BLEU-1 is
per-item clipped unigram precision without a brevity penalty.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Sequence

_STOPWORDS = {"a", "an", "the", "and"}
_TOKEN_RE = re.compile(r"\w+")
_LABEL_RE = re.compile(r"\b(CORRECT|PARTIAL|WRONG|UNKNOWN)\b")

CATEGORY_CODES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}

_LABEL_SCORES = {"CORRECT": 1.0, "PARTIAL": 0.5, "WRONG": 0.0, "UNKNOWN": 0.0}
_PASS_THRESHOLD = 0.5

_JUDGE_SYSTEM = (
    "You grade an answer against a reference answer. "
    "Reply with exactly one label: CORRECT, PARTIAL, WRONG, or UNKNOWN. "
    "Ignore length and style — a short correct answer beats a long vague one. "
    "Accept dates that refer to the same period, including relative phrasing. "
    "Use UNKNOWN only when the reference does not determine correctness."
)


def normalize_tokens(text: str) -> list[str]:
    return [
        token
        for token in _TOKEN_RE.findall(text.casefold())
        if token not in _STOPWORDS
    ]


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_tokens(prediction)
    gold_tokens = normalize_tokens(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def bleu1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_tokens(prediction)
    gold_tokens = normalize_tokens(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    return overlap / len(pred_tokens)


def normalize_category(category: str | int) -> str:
    if isinstance(category, int):
        if category not in CATEGORY_CODES:
            raise ValueError(f"unknown LoCoMo category code {category!r}")
        return CATEGORY_CODES[category]
    return category.strip().casefold()


def score_answer(prediction: str, gold: str, category: str | int) -> float:
    category = normalize_category(category)
    if category == "adversarial":
        low = prediction.casefold()
        return 1.0 if ("no information available" in low or "not mentioned" in low) else 0.0
    if category == "open-domain":
        gold = gold.split(";")[0].strip()
    if category == "multi-hop":
        gold_parts = [part.strip() for part in gold.split(",") if part.strip()]
        pred_parts = [part.strip() for part in prediction.split(",") if part.strip()]
        if not gold_parts or not pred_parts:
            return 0.0
        return sum(
            max(token_f1(part, gold_part) for part in pred_parts)
            for gold_part in gold_parts
        ) / len(gold_parts)
    return token_f1(prediction, gold)


def evidence_recall(retrieved: Sequence[str], evidence: Sequence[str]) -> float:
    if not evidence:
        return 1.0
    return len(set(retrieved) & set(evidence)) / len(set(evidence))


@dataclass(frozen=True, slots=True)
class EvalCase:
    question: str
    answer: str
    category: str
    evidence: tuple[str, ...] = ()
    id: str = ""


@dataclass(frozen=True, slots=True)
class JudgeResult:
    label: str
    score: float
    raw: str


class LLMJudge:
    """Reference-guided single-answer grader over an OpenAI-compatible LLM."""

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    def grade(self, question: str, gold: str, prediction: str) -> JudgeResult:
        prompt = (
            f"Question: {question}\n"
            f"Reference answer: {gold}\n"
            f"Candidate answer: {prediction}\n"
            "Does the candidate answer match the reference?"
        )
        raw = self._llm.chat(prompt, system=_JUDGE_SYSTEM, temperature=0.0)
        match = _LABEL_RE.search(raw.upper())
        if match is None:
            raise ValueError(f"judge returned no label: {raw!r}")
        label = match.group(1)
        return JudgeResult(label=label, score=_LABEL_SCORES[label], raw=raw)


AnswerFn = Callable[[EvalCase], tuple[str, Sequence[str]]]


def run_eval(
    cases: Sequence[EvalCase],
    answer_fn: AnswerFn,
    *,
    judge: LLMJudge | None = None,
    trials: int = 1,
) -> dict[str, Any]:
    """Run ``trials`` attempts per case; record every trial as a transcript."""
    if trials <= 0:
        raise ValueError(f"trials must be > 0, got {trials}")
    if not cases:
        raise ValueError("cases must be non-empty")

    records: list[dict[str, Any]] = []
    passed_by_case: dict[int, list[bool]] = {}
    for index, case in enumerate(cases):
        category = normalize_category(case.category)
        for trial in range(trials):
            prediction, retrieved = answer_fn(case)
            retrieved = list(retrieved)
            f1 = score_answer(prediction, case.answer, category)
            judge_score: float | None = None
            if judge is not None:
                if category == "adversarial":
                    # Gold answer is empty by design; abstention correctness is
                    # deterministic. A judge grading against "" is meaningless.
                    judge_score = f1
                else:
                    judge_score = judge.grade(case.question, case.answer, prediction).score
            passed = (judge_score if judge_score is not None else f1) >= _PASS_THRESHOLD
            passed_by_case.setdefault(index, []).append(passed)
            records.append(
                {
                    "case": case.id or str(index),
                    "question": case.question,
                    "category": category,
                    "trial": trial,
                    "prediction": prediction,
                    "gold": case.answer,
                    "retrieved": retrieved,
                    "f1": f1,
                    "bleu1": bleu1(prediction, case.answer.split(";")[0]),
                    "evidence_recall": evidence_recall(retrieved, case.evidence),
                    "judge": judge_score,
                    "passed": passed,
                }
            )

    summary = summarize(records)
    pass_hat_k = (
        sum(1 for flags in passed_by_case.values() if all(flags))
        / len(passed_by_case)
    )
    return {
        "n_cases": len(cases),
        "trials_per_case": trials,
        "n_trials": len(records),
        "trials": records,
        "summary": summary,
        "pass_hat_k": pass_hat_k,
    }


def summarize(trials: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(rows)}
        for key in ("f1", "bleu1", "evidence_recall", "judge"):
            values = [row[key] for row in rows if row.get(key) is not None]
            out[key] = sum(values) / len(values) if values else None
        return out

    per_category: dict[str, Any] = {}
    for row in trials:
        per_category.setdefault(row["category"], []).append(row)
    return {
        "overall": aggregate(list(trials)),
        "per_category": {
            category: aggregate(rows)
            for category, rows in sorted(per_category.items())
        },
    }
