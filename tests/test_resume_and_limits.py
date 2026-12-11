"""Resume, metric, verdict and limit rules: each test fails on the behaviour it guards against."""
import importlib.util
import json
from pathlib import Path

import pytest

from dr_eval.errors import APICredentialError
from dr_eval.grading import prompts, summarize
from dr_eval.grading.prompts import deepsearchqa
from dr_eval.tools import python as sandbox
from dr_eval.tools.visit import _raise_if_summary_credential_error

_ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- run_eval.py resume ------------------------------------------------------------------------

def test_resume_adds_the_missing_final_newline_to_the_file(tmp_path):
    run_eval = _script("run_eval")
    out = tmp_path / "rows.jsonl"
    out.write_text(json.dumps({"id": "a", "trajectory": [], "error": None}))  # no final newline
    assert run_eval.resume_output(str(out)) == {"a"}
    with open(out, "a") as fh:  # what the runner does next
        fh.write(json.dumps({"id": "b", "trajectory": [], "error": None}) + "\n")
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["a", "b"]


# --- grade.py resume ---------------------------------------------------------------------------

def test_grade_resume_regrades_a_rollout_that_changed(tmp_path, monkeypatch):
    grade = _script("grade")
    calls = []

    def fake_grade_rows(rows, benchmark, **kwargs):
        calls.append([r["id"] for r in rows])
        return [dict(r, is_correct=bool(r["trajectory"]), eval_output="VERDICT") for r in rows]

    monkeypatch.setattr(grade, "grade_rows", fake_grade_rows)
    monkeypatch.setattr(grade, "is_judge_error", lambda eval_output: False)
    monkeypatch.setattr(grade, "summarize", lambda graded, benchmark: {"benchmark": benchmark})
    monkeypatch.setattr(grade, "headline", lambda summary: ("x", None))
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"

    def run(rows):
        inp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        assert grade.main(["--benchmark", "gaia", "--input", str(inp), "--output", str(out),
                           "--allow-partial"]) == 0
        return {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}

    first = run([{"id": "q1__k0", "trajectory": []}, {"id": "q2__k0", "trajectory": ["ok"]}])
    assert first["q1__k0"]["is_correct"] is False
    # run_eval.py ran q1 again and it succeeded; q2 is unchanged.
    second = run([{"id": "q1__k0", "trajectory": ["ok"]}, {"id": "q2__k0", "trajectory": ["ok"]}])
    assert calls[-1] == ["q1__k0"]
    assert second["q1__k0"]["is_correct"] is True


# --- metrics -----------------------------------------------------------------------------------

def test_avg_at_k_uses_only_the_first_k_samples_of_each_question():
    rows = [
        {"id": "q1__k0", "is_correct": False}, {"id": "q1__k1", "is_correct": False},
        {"id": "q2__k0", "is_correct": False}, {"id": "q2__k1", "is_correct": False},
        {"id": "q2__k2", "is_correct": True},  # one extra sample, beyond k = 2
    ]
    s = summarize(rows, "gaia")
    assert s["k"] == 2
    assert s["avg_at_k"] == 0.0
    assert s["pass_at_k"] == 0.0


# --- DeepSearchQA verdict ----------------------------------------------------------------------

EMPTY_SET_REPLY = json.dumps({"Answer Correctness": {
    "Explanation": "The gold is the empty set and the response named nothing.",
    "Correctness Details": {},
    "Excessive Answers": [],
}})


def test_dsqa_verdict_agrees_with_f1_when_the_gold_is_the_empty_set():
    assert deepsearchqa.score(EMPTY_SET_REPLY, "None")["f1"] == 1.0
    assert prompts.parse(deepsearchqa.MODE, EMPTY_SET_REPLY, "None") is True


def test_dsqa_verdict_without_a_gold_is_unchanged():
    assert prompts.parse(deepsearchqa.MODE, EMPTY_SET_REPLY) is False


# --- summarizer credentials --------------------------------------------------------------------

class _ProviderError(Exception):
    def __init__(self, status_code, body=None):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.body = body


@pytest.mark.parametrize("exc", [
    _ProviderError(401), _ProviderError(402), _ProviderError(403),
    _ProviderError(429, {"error": {"code": "insufficient_quota"}}),
])
def test_rejected_summarizer_key_or_no_credit_stops_the_run(exc):
    with pytest.raises(APICredentialError):
        _raise_if_summary_credential_error(exc)


@pytest.mark.parametrize("exc", [_ProviderError(429), _ProviderError(500), TimeoutError()])
def test_other_summarizer_errors_are_still_retried(exc):
    _raise_if_summary_credential_error(exc)


# --- sandbox file-size limit -------------------------------------------------------------------

def test_sandbox_output_stops_at_the_file_size_limit(monkeypatch):
    monkeypatch.setattr(sandbox, "SANDBOX_MAX_FILE_BYTES", 1 << 20)
    code = "import os\nfor _ in range(4):\n    os.write(1, b'x' * (1 << 20))\n"
    out = sandbox._local_python_interpreter_impl("local", code, timeout=20)
    assert "4194304 bytes written" not in out["stdout"]
    assert out["stdout"].count("x") <= 1 << 20


def test_sandbox_file_size_limit_is_above_the_largest_paper_output():
    assert sandbox.SANDBOX_MAX_FILE_BYTES > 14_258_207
