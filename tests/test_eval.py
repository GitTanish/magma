"""Tests for evaluation graders: deterministic metrics, judge, trial aggregation."""

from __future__ import annotations

import pytest

from magma.eval import (
    EvalCase,
    LLMJudge,
    bleu1,
    evidence_recall,
    normalize_tokens,
    run_eval,
    score_answer,
    summarize,
    token_f1,
)


class StubLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def chat(self, prompt: str, *, system: str | None = None, **__kw) -> str:
        self.prompts.append(prompt)
        return self.responses.pop(0)


def test_normalize_tokens_lowercases_strips_and_drops_stopwords():
    assert normalize_tokens("The Violin, and the Guitar!") == ["violin", "guitar"]


def test_token_f1_partial_overlap():
    assert token_f1("violin and guitar", "violin") == pytest.approx(2 / 3)
    assert token_f1("violin", "violin") == 1.0
    assert token_f1("piano", "violin") == 0.0
    assert token_f1("", "violin") == 0.0


def test_score_answer_categories():
    assert score_answer("Not mentioned in the conversation.", "", "adversarial") == 1.0
    assert score_answer("Her brother Kenji.", "", "adversarial") == 0.0
    # multi-hop: gold split on commas, mean of best match per gold part
    assert score_answer("violin, Kyoto", "violin, Kyoto", "multi-hop") == 1.0
    score = score_answer("violin", "violin, Kyoto", "multi-hop")
    assert 0.0 < score < 1.0
    # open-domain: only first gold alternative counts
    assert score_answer("rain", "rain; heavy rain", "open-domain") == 1.0
    # numeric LoCoMo category codes accepted
    assert score_answer("Not mentioned.", "", 5) == 1.0
    assert score_answer("Kyoto", "Kyoto", 4) == 1.0


def test_bleu1_clipped_unigram_precision():
    assert bleu1("violin violin violin", "violin") == pytest.approx(1 / 3)
    assert bleu1("violin", "violin") == 1.0
    assert bleu1("", "violin") == 0.0


def test_evidence_recall():
    assert evidence_recall(["a", "b", "c"], ["b", "c"]) == 1.0
    assert evidence_recall(["a"], ["b", "c"]) == 0.0
    assert evidence_recall([], []) == 1.0


def test_summarize_reports_per_category_and_overall():
    trials = [
        {"category": "temporal", "f1": 1.0, "bleu1": 1.0, "evidence_recall": 1.0, "judge": 1.0},
        {"category": "temporal", "f1": 0.0, "bleu1": 0.0, "evidence_recall": 0.5, "judge": 0.0},
        {"category": "adversarial", "f1": 1.0, "bleu1": 0.0, "evidence_recall": 1.0, "judge": 1.0},
    ]

    summary = summarize(trials)

    assert summary["overall"]["n"] == 3
    assert summary["overall"]["f1"] == pytest.approx(2 / 3)
    assert summary["per_category"]["temporal"]["f1"] == pytest.approx(0.5)
    assert summary["per_category"]["adversarial"]["n"] == 1
    assert summary["overall"]["judge"] == pytest.approx(2 / 3)


def test_judge_parses_labels_and_unknown_escape():
    judge = LLMJudge(StubLLM(["CORRECT"]))
    result = judge.grade("?", "violin", "violin")
    assert result.label == "CORRECT" and result.score == 1.0

    judge = LLMJudge(StubLLM(["importance: UNKNOWN — not enough information"]))
    result = judge.grade("?", "violin", "maybe piano")
    assert result.label == "UNKNOWN" and result.score == 0.0

    judge = LLMJudge(StubLLM(["PARTIAL"]))
    assert judge.grade("?", "violin, Kyoto", "violin").score == 0.5


def test_judge_rejects_unparseable_output():
    judge = LLMJudge(StubLLM(["the answer seems fine to me"]))

    with pytest.raises(ValueError, match="judge"):
        judge.grade("?", "violin", "violin")


def test_run_eval_records_trials_and_pass_hat_k():
    cases = [
        EvalCase("What instrument?", "violin", "single-hop", evidence=("e1",)),
        EvalCase("When?", "May 2023", "temporal", evidence=("e2",)),
    ]
    attempts = {"n": 0}

    def flaky(case: EvalCase):
        if case.question == "When?":
            attempts["n"] += 1
            if attempts["n"] == 2:
                return "December 2019", ["e2"]
        return case.answer, list(case.evidence)

    report = run_eval(cases, flaky, trials=2)

    assert report["n_trials"] == 4
    assert report["summary"]["overall"]["f1"] == pytest.approx(0.75)
    # one case failed a trial -> pass^k (all trials pass) = 1/2
    assert report["pass_hat_k"] == pytest.approx(0.5)
    assert report["trials"][0]["retrieved"] == ["e1"]


def test_run_eval_with_judge_uses_judge_for_pass():
    cases = [EvalCase("Q?", "violin", "single-hop")]
    judge = LLMJudge(StubLLM(["CORRECT"]))

    report = run_eval(cases, lambda c: ("violin", []), judge=judge)

    assert report["summary"]["overall"]["judge"] == 1.0
    assert report["pass_hat_k"] == 1.0


def test_run_eval_adversarial_judge_uses_deterministic_abstention():
    # Gold is empty by design; the judge must not grade against "".
    cases = [EvalCase("Q?", "", "adversarial")]
    judge = LLMJudge(StubLLM(["WRONG"]))

    report = run_eval(
        cases, lambda c: ("Not mentioned in the conversation.", []), judge=judge
    )

    assert report["trials"][0]["judge"] == 1.0
    assert judge._llm.prompts == []  # judge LLM never consulted


def test_tiny_suite_is_balanced_and_evidence_refs_resolve():
    import json
    from pathlib import Path

    data = json.loads(
        (Path(__file__).parent.parent / "data" / "tiny.json").read_text(
            encoding="utf-8"
        )
    )
    refs = {
        utterance["ref"]
        for session in data["sessions"]
        for utterance in session["utterances"]
    }
    timestamps = [session["timestamp"] for session in data["sessions"]]

    assert timestamps == sorted(timestamps)
    categories = {case["category"] for case in data["qa"]}
    assert categories == {
        "single-hop",
        "multi-hop",
        "temporal",
        "open-domain",
        "adversarial",
    }
    for case in data["qa"]:
        assert set(case["evidence"]) <= refs
        if case["category"] == "adversarial":
            assert case["answer"] == "" and case["evidence"] == []
        else:
            assert case["answer"] and case["evidence"]
