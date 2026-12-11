"""The request the model receives (port of the original harness, protocol `nemo_gym_ourtools`).

NVIDIA NeMo Gym's BrowseComp agent prompt (NeMo Gym, pinned e446e4f, Apache-2.0): the General Agent system
prompt with today's date, and the Explanation / Exact Answer / Confidence format appended after the question.
"""
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple

DATE_PLACEHOLDER = "{date}"

NEMO_GYM_SYSTEM_PROMPT = (
    "You are a General Agent. Today's date: {date}. "
    "Your mission is to leverage a diverse set of tools to help the user conduct "
    "an in-depth investigation of their question, continuously reflect, and "
    "ultimately deliver a precise answer.\n\n"
    "Throughout the investigation, strictly observe the following principles:\n"
    "1. Whenever you encounter uncertain information, proactively invoke search "
    "tools to verify it.\n"
    "2. You can only invoke one tool in each round.\n"
    "3. Prioritize high-credibility sources (authoritative websites, academic "
    "databases, professional media) and maintain a critical stance toward "
    "low-credibility ones. Cite the source of any information you use with "
    "a format [^index^].\n"
    "4. You should not respond to the user with a counter-question, but instead "
    "do your best to provide an accurate answer.\n"
    "5. When providing the final answer, begin by explaining the reasoning "
    "process. Avoid presenting only the final answer, as this makes it "
    "difficult to understand."
)

NEMO_GYM_QUERY_SUFFIX = (
    "\n\nYour response should be in the following format:\n"
    "Explanation: {your explanation for your final answer}\n"
    "Exact Answer: {your succinct, final answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}"
)


@dataclass(frozen=True)
class AnswerFormat:
    """How the grader reads the answer: the first `accept` pattern that matches; with
    `fallback_last_assistant`, the whole last message when none matches."""

    accept: Tuple[str, ...]
    tag_expected: bool
    fallback_last_assistant: bool = False

    def extract(self, text: str) -> Optional[str]:
        for pat in self.accept:
            m = re.search(pat, text, re.MULTILINE | re.DOTALL)
            if m:
                return (m.group(1) if m.groups() else m.group(0)).strip()
        return None


@dataclass(frozen=True)
class Protocol:
    """The `nemo_gym_ourtools` protocol: Gym's system prompt as a literal, Gym's answer format as a suffix to
    the question, Gym's loop rules, a 400-turn budget."""

    name: str
    system_prompt: Optional[str]
    turns: Optional[int]
    answer_contract: Optional[str]
    contract_position: str
    answer_format: AnswerFormat
    loop_rules: str

    def builds_our_system_turn(self) -> bool:
        return self.system_prompt is None

    def needs_benchmark(self) -> bool:
        return self.answer_contract is None

    def resolve_contract(self, benchmark_contract: Optional[str] = None) -> str:
        if self.answer_contract is None:
            if benchmark_contract is None:
                raise ValueError(f"{self.name}: answer_contract is None and no benchmark contract was given")
            return benchmark_contract
        return self.answer_contract

    def system_slot_contract(self, benchmark_contract: Optional[str] = None) -> Optional[str]:
        if not self.builds_our_system_turn():
            return None
        return self.resolve_contract(benchmark_contract)

    def user_channel_contract(self, benchmark_contract: Optional[str] = None) -> str:
        if self.builds_our_system_turn():
            return ""
        return self.resolve_contract(benchmark_contract) or ""

    def _place_contract(self, question: str, contract: str) -> str:
        if not contract:
            return question
        if self.contract_position == "suffix":
            return f"{question}{contract}"
        return f"{contract}\n\n{question}"

    def apply_to_question(self, text: str, benchmark_contract: Optional[str] = None) -> str:
        """The user turn: the question with the answer format appended. Refuses a question that already
        carries the format, so it is never sent twice."""
        contract = self.user_channel_contract(benchmark_contract)
        if contract and contract in text:
            raise ValueError(f"{self.name}: the answer contract is already present in this question")
        return self._place_contract(text, contract)

    def system_prompt_override(self, now: Optional[datetime] = None) -> Optional[str]:
        """The system prompt with `{date}` filled with today's date (%Y-%m-%d). Pass `now` to pin the date."""
        if self.system_prompt and DATE_PLACEHOLDER in self.system_prompt:
            return self.system_prompt.replace(
                DATE_PLACEHOLDER, (now or datetime.now()).strftime("%Y-%m-%d")
            )
        return self.system_prompt


NEMO_GYM_OURTOOLS = Protocol(
    name="nemo_gym_ourtools",
    system_prompt=NEMO_GYM_SYSTEM_PROMPT,
    turns=400,
    answer_contract=NEMO_GYM_QUERY_SUFFIX,
    contract_position="suffix",
    answer_format=AnswerFormat(
        accept=(r"(?mi)\A.*^[ \t]*Exact Answer:[ \t]*(.+?)\s*(?=^[ \t]*Confidence:|\Z)",),
        tag_expected=False,
        fallback_last_assistant=True,
    ),
    loop_rules="nemo_gym",
)
