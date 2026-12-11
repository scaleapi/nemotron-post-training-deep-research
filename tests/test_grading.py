"""Offline tests of answer extraction, the canary rule and the metrics (scripted judge, no network)."""
from dr_eval.grading import agrade_rows, pred_answer_for, summarize

TRAJ = [
    {"role": "assistant", "content": "plan\n</think>\n<tool_call>\n<function=search>x</function>\n</tool_call>"},
    {"role": "user", "content": "<tool_response>\nr\n</tool_response>"},
    {"role": "assistant", "content": "I recall Exact Answer: draft\n</think>\nExplanation: e\nExact Answer: Paris\nConfidence: 80%"},
    {"role": "system", "content": "<protocol>nemo_gym_ourtools</protocol>"},
    {"role": "system", "content": "<exhaustion_exit>none</exhaustion_exit>"},
]


def test_judged_answer_is_last_exact_answer_after_reasoning():
    assert pred_answer_for(TRAJ) == "Paris"


async def _judge_says(text):
    async def acompletion(**kw):
        class R:
            class choices:  # noqa: N801
                pass
        msg = type("M", (), {"content": text})()
        R.choices = [type("C", (), {"message": msg, "finish_reason": "stop"})()]
        return R
    return acompletion


async def test_gaia_match_and_canary_and_metrics():
    rows = [{"id": f"{q}__k{k}", "question": "Capital of France?", "answer": "Paris", "trajectory": TRAJ}
            for q in (1, 2) for k in range(3)]
    graded = await agrade_rows(rows, "gaia", acompletion=await _judge_says("Same city.\nVERDICT: MATCH"))
    assert all(r["is_correct"] for r in graded)
    s = summarize(graded, "gaia")
    assert s["avg_at_k"] == 1.0 and s["k"] == 3 and s["n_questions"] == 2

    leaked = [dict(rows[0], canary="CANARY-123",
                   trajectory=TRAJ[:1] + [{"role": "user", "content": "<tool_response>\nCANARY-123\n</tool_response>"}] + TRAJ[2:])]
    out = await agrade_rows(leaked, "hle", acompletion=await _judge_says(
        '{"extracted_final_answer": "Paris", "reasoning": "", "correct": "yes", "confidence": 80, "strict": true}'))
    assert out[0]["is_correct_pre_canary"] in (True, False) and out[0]["is_correct"] is False
