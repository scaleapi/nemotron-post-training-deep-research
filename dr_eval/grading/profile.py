"""The `internal` grader profile, as it graded the Table 2 RL row, with replacement judges.

One block per benchmark: the prompt mode, the judge model, the sampling sent with every judge
request, and the one-line deviation from the published protocol that is stamped on every graded
row. The prompts and the reply parsing are the paper's. The paper's judges are shut down or have a
shutdown date, so each block names a replacement judge that gave the paper's verdicts when it
regraded the paper's own rollouts (README, "Judges"). litellm routes the judge ids to the
provider (`openai/...` reads OPENAI_API_KEY, `gemini/...` reads GEMINI_API_KEY).
"""

from __future__ import annotations

import dataclasses
import types
from typing import Any, Mapping, Optional

# The paper's judges (the Table 2 numbers were graded with these).
PAPER_O3_MINI = "openai/o3-mini"  # HLE, BrowseComp. OpenAI shut it down on 2026-10-23.
O3_MINI_DATED = "openai/o3-mini-2025-01-31"  # the snapshot that HLE's own grader pins
PAPER_GPT_41 = "openai/gpt-4.1-2025-04-14"  # GAIA. OpenAI shuts it down on 2027-01-14.
PAPER_GEMINI_FLASH = "gemini/gemini-2.5-flash"  # DeepSearchQA. From 2026-12-01 the Gemini API sends it to a newer model.

# The replacement judges, used by default. README "Judges" gives their parity with the paper's verdicts.
HLE_JUDGE = "openai/gpt-6.1-terra"
BROWSECOMP_JUDGE = "openai/gpt-6.1-terra"
GAIA_JUDGE = "openai/gpt-6-luna"
DEEPSEARCHQA_JUDGE = "gemini/gemini-3.8-flash"

# Sampling presets. The OpenAI judges get no sampling parameters: the o-series rejects
# temperature and top_p (HTTP 400), and the parity checks of the replacement judges sent none.
PINNED: Mapping[str, Any] = {"temperature": 0}
UNPINNED: Mapping[str, Any] = {}

PROFILE_NAME = "internal"


@dataclasses.dataclass(frozen=True)
class GraderSpec:
    """Port of the original harness's GraderSpec (fields the four
    Table 2 benchmarks use)."""

    mode: str
    judge: str
    sampling: Mapping[str, Any]
    deviates_from_official: Optional[str]
    profile: str
    benchmark: str

    def __post_init__(self):
        object.__setattr__(self, "sampling", types.MappingProxyType(dict(self.sampling)))

    # Port of the original harness's GraderSpec.stamp.
    def stamp(self) -> dict:
        """The provenance fields written onto every graded row."""
        return {
            "grader_profile": self.profile,
            "grader_judge": self.judge,
            "grader_sampling": dict(self.sampling),
            "grader_mode": self.mode,
            "deviates_from_official": self.deviates_from_official,
        }


# Port of the original harness's HLE_OURS.
HLE_OURS = dict(
    mode="hle",
    judge=HLE_JUDGE,
    sampling=UNPINNED,
    deviates_from_official=(
        f"judge substituted: {HLE_JUDGE} replaces {O3_MINI_DATED}, the snapshot HLE's own grader "
        f"pins, and the paper's {PAPER_O3_MINI} (both shut down). The judge id has no date, so the "
        "model behind this number can change without the configuration changing"
    ),
)
# Port of the original harness's BROWSECOMP_OURS.
BROWSECOMP_OURS = dict(
    mode="hle",
    judge=BROWSECOMP_JUDGE,
    sampling=UNPINNED,
    deviates_from_official=(
        f"judge substituted: {BROWSECOMP_JUDGE} on HLE's grader template replaces BrowseComp's "
        f"official simple-evals grader ({PAPER_GPT_41} at temperature 0.5), so this is "
        f"not an official-protocol BrowseComp number. It also replaces the paper's {PAPER_O3_MINI} "
        "(shut down)"
    ),
)
# Port of the original harness's GAIA_JUDGE_STRICT.
GAIA_JUDGE_STRICT = dict(
    mode="equivalence_strict",
    judge=GAIA_JUDGE,
    sampling=UNPINNED,
    deviates_from_official=(
        "an LLM judge on the upgraded verdict-token prompt REPLACES GAIA's published exact "
        "matching, which no profile that grades GAIA this way reproduces. Measured 2026-07-30 "
        f"over 98 GAIA answers, the paper's judge ({PAPER_GPT_41}) scores 9.2 points HIGHER than the official scorer "
        "(0.6224 vs 0.5306), every disagreement being a formatting difference the scorer "
        "rejects, so this is not an official-protocol GAIA number: GAIA's own scorer gives "
        "that one. The prompt upgrade itself: the verdict is a delimited MATCH/MISMATCH token "
        "parsed anchored and failing closed. The judge is substituted: "
        f"{GAIA_JUDGE} with no sampling parameters replaces {PAPER_GPT_41} at temperature 0"
    ),
)
# Port of the original harness's DEEPSEARCHQA_PROSE_TOLERANT.
DEEPSEARCHQA_PROSE_TOLERANT = dict(
    mode="deepsearchqa_prose_tolerant",
    judge=DEEPSEARCHQA_JUDGE,
    sampling=PINNED,
    deviates_from_official=(
        "sampling pinned to temperature 0, and the Excessive Answers instruction clarified: "
        "the published rubric lets a judge count an answer's own supporting narrative as an "
        "excessive answer, which scored 4 of 2,730 rows incorrect after the judge had found "
        "every gold item. The published rubric gives a number comparable with published "
        "DeepSearchQA results. The judge is substituted: "
        f"{DEEPSEARCHQA_JUDGE} replaces the paper's {PAPER_GEMINI_FLASH}"
    ),
)

#: CLI benchmark name -> (internal benchmark key, block). The internal key is what the internal
#: grader resolved from the rollout filename (hle_text_full, gaia_text -> gaia,
#: browsecomp_full -> browsecomp, deepsearchqa).
BENCHMARKS = {
    "hle": ("hle_text_full", HLE_OURS),
    "gaia": ("gaia", GAIA_JUDGE_STRICT),
    "browsecomp": ("browsecomp", BROWSECOMP_OURS),
    "deepsearchqa": ("deepsearchqa", DEEPSEARCHQA_PROSE_TOLERANT),
}


def resolve(benchmark: str) -> GraderSpec:
    """The grader for one of: hle, gaia, browsecomp, deepsearchqa."""
    try:
        key, block = BENCHMARKS[benchmark]
    except KeyError:
        raise ValueError(f"unknown benchmark {benchmark!r}; choose from {sorted(BENCHMARKS)}")
    return GraderSpec(
        mode=block["mode"],
        judge=block["judge"],
        sampling=block["sampling"],
        deviates_from_official=block["deviates_from_official"],
        profile=PROFILE_NAME,
        benchmark=key,
    )
