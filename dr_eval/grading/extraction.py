"""The answer the judge sees: read from the trajectory the loop wrote.

The Table 2 rollouts ran under the `nemo_gym_ourtools` protocol. Its answer format is not an
<answer> tag. The grader reads the LAST content-bearing assistant message, removes the reasoning
(everything up to the last </think>) and the tool-call markup, and takes the LAST
`Exact Answer:` block up to the `Confidence:` line. When no such block exists, the whole
message is the answer, which is what NeMo Gym's own judge receives.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional

# The loop and the grader read answers with the same helpers and the same answer format, so they
# are imported from one place (dr_eval.markers, dr_eval.protocol) and a fix reaches both.
from dr_eval.markers import (  # noqa: F401  (re-exported for callers of this module)
    _GYM_CALL_MARKUP_RES,
    _GYM_THINK_RE,
    _maybe_model_dump,
    gym_bare_close,
    gym_judged_text,
    gym_message_text,
    gym_reasoning_cut,
    gym_visible_text,
)
from dr_eval.protocol import NEMO_GYM_OURTOOLS, AnswerFormat


# ---------------------------------------------------------------------------------------------
# The protocol marker the loop appends: {"role": "system", "content": "<protocol>NAME</protocol>"}
# ---------------------------------------------------------------------------------------------
# Port of the original harness's _PROTOCOL_MARKER_RE.
_PROTOCOL_MARKER_RE = re.compile(r"<protocol>\s*([A-Za-z0-9_.-]+)\s*</protocol>")


# Port of the original harness's read_protocol.
def read_protocol(messages: List[Any]) -> Optional[str]:
    """The protocol name a trajectory recorded, or ``None`` when it recorded none."""
    for message in reversed(list(messages or [])):
        msg = _maybe_model_dump(message)
        if not isinstance(msg, dict) or msg.get("role") != "system":
            continue
        match = _PROTOCOL_MARKER_RE.fullmatch(str(msg.get("content") or "").strip())
        if match:
            return match.group(1)
    return None


# ---------------------------------------------------------------------------------------------
# The protocol's answer format.
# ---------------------------------------------------------------------------------------------
# Port of the original harness's NEMO_GYM.answer_format
# (`nemo_gym_ourtools` inherits it unchanged). The LAST `Exact Answer:` block, through to the
# `Confidence:` line or the end of the message.
NEMO_GYM_ANSWER_FORMAT: AnswerFormat = NEMO_GYM_OURTOOLS.answer_format

#: Protocols whose answer format is NEMO_GYM_ANSWER_FORMAT. The Table 2 rollouts record
#: `nemo_gym_ourtools`.
GYM_PROTOCOLS = frozenset({"nemo_gym", "nemo_gym_ourtools"})


# Port of the original harness's protocol_answer_text.
def protocol_answer_text(messages, answer_format: AnswerFormat) -> str:
    """The graded answer under a protocol's own AnswerFormat, read from the LAST
    content-bearing assistant message only, after its reasoning."""
    text = gym_judged_text(messages)
    if not text:
        return ""
    extracted = answer_format.extract(text)
    if extracted:
        return extracted
    return text if answer_format.fallback_last_assistant else ""


# Port of the original harness's pred_answer_for, for the protocol path the
# Table 2 rows take (internal profile, no whole-response or last-message switch).
def pred_answer_for(messages) -> str:
    """The answer text the judge is given for one trajectory.

    The internal grader reads the protocol name off the trajectory's `<protocol>` marker and
    extracts with that protocol's answer format. dr_eval runs only the NeMo Gym protocol, so a
    trajectory with no marker is read with the same format. A marker that names another
    protocol is an error: its answer format is not ported here.
    """
    name = read_protocol(messages)
    if name is not None and name not in GYM_PROTOCOLS:
        raise ValueError(
            f"trajectory names protocol {name!r}; dr_eval grades only {sorted(GYM_PROTOCOLS)}"
        )
    return protocol_answer_text(messages, NEMO_GYM_ANSWER_FORMAT)
