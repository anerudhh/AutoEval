"""Tests for the LangGraph critique-refine-verify loop, using a scripted fake LLM."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from autoeval.critique_parser import is_clean_critique, parse_critique, parse_verdict  # noqa: E402
from autoeval.graph import build_graph, recursion_limit_for, termination_reason  # noqa: E402
from autoeval.pipeline import AutoEvalPipeline  # noqa: E402

DIRTY_CRITIQUE = """1) Issues:
- Too vague
2) Missing details:
- No example
3) Risky/possibly false claims:
- None
4) Rewrite instructions:
- Add an example
"""

CLEAN_CRITIQUE = """1) Issues:
- None
2) Missing details:
- None
3) Risky/possibly false claims:
- None
4) Rewrite instructions:
- None
"""


class FakeLLM:
    """Answers by prompt type. `verdicts` is consumed one per verify call."""

    def __init__(self, verdicts, critique=DIRTY_CRITIQUE, refine_same=False):
        self.verdicts = list(verdicts)
        self.critique = critique
        self.refine_same = refine_same
        self.calls = []
        self.n_refine = 0

    def generate(self, prompt, **kwargs):
        if prompt.startswith("You are a helpful assistant."):
            kind, out = "generate", "draft answer"
        elif prompt.startswith("You are a strict but helpful reviewer."):
            kind, out = "critique", self.critique
        elif prompt.startswith("You are an expert editor."):
            self.n_refine += 1
            kind = "refine"
            out = "draft answer" if self.refine_same else f"refined answer v{self.n_refine}"
        elif prompt.startswith("You are a verifier."):
            kind = "verify"
            out = f"- looks fine\nVERDICT: {self.verdicts.pop(0)}"
        else:
            raise AssertionError(f"unexpected prompt: {prompt[:60]}")
        self.calls.append((kind, prompt))
        return out

    def kinds(self):
        return [k for k, _ in self.calls]


@pytest.fixture(autouse=True)
def _no_tracing(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")


def test_passes_first_time():
    llm = FakeLLM(["PASS"])
    out = AutoEvalPipeline(llm=llm, max_retries=2).run("task")
    assert llm.kinds() == ["generate", "critique", "refine", "verify"]
    assert out["stop_reason"] == "verified"
    assert out["iterations"] == 1
    assert out["refined_answer"] == "refined answer v1"


def test_retries_then_passes_and_feeds_back_verifier():
    llm = FakeLLM(["FAIL", "PASS"])
    out = AutoEvalPipeline(llm=llm, max_retries=2).run("task", return_prompts=True)
    assert llm.kinds() == ["generate"] + ["critique", "refine", "verify"] * 2
    assert out["stop_reason"] == "verified"
    assert out["iterations"] == 2
    assert out["refined_answer"] == "refined answer v2"
    assert [h["verdict"] for h in out["history"]] == ["fail", "pass"]
    # second critique sees the first answer's refinement and the verifier's feedback
    second_critique = [p for k, p in llm.calls if k == "critique"][1]
    assert "refined answer v1" in second_critique and "VERIFIER rejected" in second_critique
    assert out["prompts"]["gen"].startswith("You are a helpful assistant.")
    assert len(out["prompts"]["all"]) == 7


def test_stops_at_max_retries():
    llm = FakeLLM(["FAIL"] * 10)
    out = AutoEvalPipeline(llm=llm, max_retries=2).run("task")
    assert out["stop_reason"] == "max_retries"
    assert out["iterations"] == 3  # 1 initial cycle + 2 retries
    assert llm.kinds().count("verify") == 3


def test_zero_retries_runs_single_cycle():
    llm = FakeLLM(["FAIL"])
    out = AutoEvalPipeline(llm=llm, max_retries=0).run("task")
    assert out["stop_reason"] == "max_retries"
    assert out["iterations"] == 1


def test_unknown_verdict_is_not_a_pass():
    llm = FakeLLM(["MAYBE"] * 5)
    out = AutoEvalPipeline(llm=llm, max_retries=1).run("task")
    assert out["verdict"] == "unknown"
    assert out["stop_reason"] == "max_retries"


def test_clean_critique_skips_refine():
    llm = FakeLLM(["PASS"], critique=CLEAN_CRITIQUE)
    out = AutoEvalPipeline(llm=llm).run("task")
    assert llm.kinds() == ["generate", "critique", "verify"]
    assert out["refined_answer"] == "draft answer"
    assert out["history"][0]["refined"] is False


def test_no_progress_stops_early():
    llm = FakeLLM(["FAIL"] * 5, refine_same=True)
    out = AutoEvalPipeline(llm=llm, max_retries=3).run("task")
    assert out["stop_reason"] == "no_progress"
    assert out["iterations"] == 1


def test_recursion_limit_covers_worst_case():
    for r in range(5):
        llm = FakeLLM(["FAIL"] * (r + 1))
        graph = build_graph(llm)
        graph.invoke({"task": "t", "max_retries": r},
                     config={"recursion_limit": recursion_limit_for(r)})


def test_termination_reason_priority():
    assert termination_reason({"verdict": "pass", "iteration": 9, "max_retries": 0}) == "verified"
    assert termination_reason({"verdict": "fail", "iteration": 1, "max_retries": 2}) is None
    assert termination_reason({"verdict": "fail", "iteration": 3, "max_retries": 2}) == "max_retries"


def test_parsers():
    assert parse_verdict("- ok\nVERDICT: PASS") == "pass"
    assert parse_verdict("verdict: fail") == "fail"
    assert parse_verdict("VERDICT: PASS\n...\nVERDICT: FAIL") == "fail"
    assert parse_verdict("no verdict") == "unknown"
    assert is_clean_critique(parse_critique(CLEAN_CRITIQUE))
    assert not is_clean_critique(parse_critique(DIRTY_CRITIQUE))
    assert not is_clean_critique(parse_critique("[MOCK MODE]"))
