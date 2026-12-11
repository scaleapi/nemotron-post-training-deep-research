"""Source-gate blocklists: the effective marker lists the Table 2 eval ran under.

These are the lists of the 20260715 gate snapshot, which the eval image appended to the end of the
internal source-gate module, so they were the module's final state. A URL (or a python payload) is
blocked for a benchmark when it contains any marker of that benchmark, compared lowercase.

Markers per benchmark: hle 7, browsecomp 14, gaia 11, deepsearchqa 9.
"""

# Port of the 20260715 snapshot override of the original harness's _GLOBAL
#. Applied for every gated benchmark.
GLOBAL: tuple[str, ...] = ("huggingface.co/datasets", "huggingface.co/spaces")

# Port of the 20260715 snapshot override of source_gate.py:_BLOCKED, limited to the
# four benchmarks of the eval.
BLOCKED: dict[str, tuple[str, ...]] = {
    "browsecomp": (
        "browsecomp",
        "browse_comp",
        "browse-comp",
        "simple-evals",
        "simple_evals",
        "bcplus",
        "bcp-plan",
        "rl-rag",
        "zai-org/glm-4.5",
        "2504.12516",
        "817565aee3bde8719fbaea364c985f9601b9018d",
        "8036af88101c2657a26e8e111920ef1c2911fc51",
    ),
    "deepsearchqa": (
        "deepsearchqa",
        "dsqa-full",
        "google/deepsearchqa",
        "kaggle.com/benchmarks/google/dsqa",
        "benchmarks/google/dsqa",
        "gist.githubusercontent.com/anshultomar746",
        "gist.github.com/anshultomar746",
    ),
    "gaia": (
        "gaia_web.jsonl",
        "gaia_validation",
        "gaia-benchmark/gaia",
        "gaia-subset-benchmark",
        "cmriat/gaia",
        "trail-benchmark",
        "hal.cs.princeton.edu/reliability/benchmark",
        "minorjerry/webvoyager",
        "chromaflow-gaia-benchmark",
    ),
    "hle": (
        "hle_rlvr",
        "humanitylastexam",
        "humanity-last-exam",
        "hle_math_exact_match",
        "medical-eval-humanit",
    ),
}

# Port of source_gate.py:_EFFECTIVE (20260715 snapshot): global markers first,
# then the benchmark's own, in that order.
EFFECTIVE: dict[str, tuple[str, ...]] = {b: GLOBAL + subs for b, subs in BLOCKED.items()}
