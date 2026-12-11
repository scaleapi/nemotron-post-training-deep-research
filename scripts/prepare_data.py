"""Build the four benchmark files of the paper's Table 2 from their official sources.

    python scripts/prepare_data.py --out data/            # all four
    python scripts/prepare_data.py --out data/ --only browsecomp deepsearchqa

Sources, each pinned to the version below:
- HLE: Hugging Face `cais/hle` at HLE_REVISION (gated: accept its terms, then `hf auth login`), split test, the
  2,158 text-only questions (no image).
- GAIA: Hugging Face `gaia-benchmark/GAIA` at GAIA_REVISION (gated), 2023 validation, the 103 text-only questions
  listed by task_id in GAIA_TEXT_TASKS, with the paper's row ids.
- BrowseComp: OpenAI simple-evals `browse_comp_test_set.csv` (1,266 questions, decrypted with each row's canary),
  checked against BROWSECOMP_SHA256.
- DeepSearchQA: Hugging Face `google/deepsearchqa` at DSQA_REVISION, DSQA-full.csv (900 questions).

On 2026-12-08 the four files this script built were equal, row for row (id, question, reference answer and
dataset system message), to the input files of the paper's runs. For GAIA, every JSON line was equal.

A source that fails (for example a gated set without access) is reported, the other sources are still built, and
the script then exits with status 1.

Each output row is {"id", "messages", "metadata"}; metadata.gt_final_answer is the reference answer. The agent
reads only the user message (the question); the dataset's own system message is kept for completeness and the
agent drops it. No benchmark data is stored in this repository.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path

HLE_REVISION = "5a81a4c7271a2a2a312b9a690f0c2fde837e4c29"
# The last GAIA commit with 2023/validation/metadata.jsonl (the next one, 682dd72, converts it to parquet).
GAIA_REVISION = "897f2dfbb5c952b5c3c1509e648381f9c7b70316"
DSQA_REVISION = "b2623f8653065c2672de6d941fc5434cd652376c"
BROWSECOMP_URL = "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"
BROWSECOMP_SHA256 = "7b24471cd5b3eb2a46830a14802b5c029ea62f488ff75a0f88af7923d1454abf"
DSQA_URL = f"https://huggingface.co/datasets/google/deepsearchqa/resolve/{DSQA_REVISION}/DSQA-full.csv"

# The answer-format system messages the dataset files carry (HLE's and BrowseComp's, GAIA's). The agent loop
# drops a dataset system message and sends NeMo Gym's prompt instead; they are kept so the files are complete.
FORMAT_SYSTEM = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your answer choice}\n"
    "Answer: {your chosen answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}"
)
GAIA_SYSTEM = (
    "You are a general AI assistant. I will ask you a question. Report your thoughts, and finish your answer "
    "with the following template: FINAL ANSWER: [YOUR FINAL ANSWER]. YOUR FINAL ANSWER should be a number OR as "
    "few words as possible OR a comma separated list of numbers and/or strings. If you are asked for a number, "
    "don't use comma to write your number neither use units such as $ or percent sign unless specified "
    "otherwise. If you are asked for a string, don't use articles, neither abbreviations (e.g. for cities), and "
    "write the digits in plain text unless specified otherwise. If you are asked for a comma separated list, "
    "apply the above rules depending of whether the element to be put in the list is a number or a string."
)

# The paper's 103 text-only GAIA validation questions: (the paper's row id, GAIA task_id), in the paper's order.
# The 24 other questions with no attached file need a video or an image, so they are not in this set.
GAIA_TEXT_TASKS = [
    (1, "17b5a6a3-bc87-42e8-b0fb-6ab0781ef2cc"),
    (2, "04a04a9b-226c-43fd-b319-d5e89743676f"),
    (3, "14569e28-c88c-43e4-8c32-097d35b9a67d"),
    (4, "e1fc63a2-da7a-432f-be78-7c4a95598703"),
    (6, "8e867cd7-cff9-4e6c-867a-ff5ddc2550be"),
    (7, "3627a8be-a77f-41bb-b807-7e1bd4c0ebdf"),
    (8, "7619a514-5fa8-43ef-9143-83b66a43d7a4"),
    (9, "ec09fa32-d03f-4bf8-84b0-1f16922c3ae4"),
    (10, "676e5e31-a554-4acc-9286-b60d90a92d26"),
    (12, "2a649bb1-795f-4a01-b3be-9a01868dae73"),
    (13, "87c610df-bef7-4932-b950-1d83ef4e282b"),
    (15, "dd3c7503-f62a-4bd0-9f67-1b63b94194cc"),
    (16, "5d0080cb-90d7-4712-bc33-848150e917d3"),
    (19, "46719c30-f4c3-4cad-be07-d5cb21eee6bb"),
    (22, "4b6bb5f7-f634-410e-815d-e673ab7f8632"),
    (23, "f0f46385-fc03-4599-b5d3-f56496c3e69f"),
    (24, "384d0dd8-e8a4-4cfe-963c-d37f256e7662"),
    (25, "e4e91f1c-1dcd-439e-9fdd-cb976f5293fd"),
    (26, "56137764-b4e0-45b8-9c52-1866420c3df5"),
    (27, "de9887f5-ead8-4727-876f-5a4078f8598c"),
    (30, "0ff53813-3367-4f43-bcbd-3fd725c1bf4b"),
    (31, "983bba7c-c092-455f-b6c9-7857003d48fc"),
    (32, "a7feb290-76bb-4cb7-8800-7edaf7954f2f"),
    (34, "2d83110e-a098-4ebb-9987-066c06fa42d0"),
    (35, "33d8ea3b-6c6b-4ff1-803d-7e270dea8a57"),
    (38, "e8cb5b03-41e0-4086-99e5-f6806cd97211"),
    (39, "27d5d136-8563-469e-92bf-fd103c28b57c"),
    (40, "dc28cf18-6431-458b-83ef-64b3ce566c10"),
    (41, "b816bfce-3d80-4913-a07d-69b752ce6377"),
    (42, "f46b4380-207e-4434-820b-f32ce04ae2a4"),
    (43, "72e110e7-464c-453c-a309-90a95aed6538"),
    (44, "05407167-39ec-4d3a-a234-73a9120c325d"),
    (45, "b9763138-c053-4832-9f55-86200cb1f99c"),
    (46, "16d825ff-1623-4176-a5b5-42e0f5c2b0ac"),
    (49, "544b7f0c-173a-4377-8d56-57b36eb26ddf"),
    (50, "42576abe-0deb-4869-8c63-225c2d75a95a"),
    (51, "6b078778-0b90-464d-83f6-59511c811b01"),
    (52, "b415aba4-4b68-4fc6-9b89-2c812e55a3e1"),
    (54, "08cae58d-4084-4616-b6dd-dd6534e4825b"),
    (56, "2dfc4c37-fec1-4518-84a7-10095d30ad75"),
    (57, "935e2cff-ae78-4218-b3f5-115589b19dae"),
    (58, "4fc2f1ae-8625-45b5-ab34-ad4433bc21f8"),
    (59, "5188369a-3bbe-43d8-8b94-11558f909a08"),
    (60, "9f41b083-683e-4dcf-9185-ccfeaa88fa45"),
    (61, "6f37996b-2ac7-44b0-8e68-6d28256631b4"),
    (62, "56db2318-640f-477a-a82f-bc93ad13e882"),
    (67, "71345b0a-9c7d-4b50-b2bf-937ec5879845"),
    (68, "72c06643-a2fa-4186-aa5c-9ec33ae9b445"),
    (69, "ebbc1f13-d24d-40df-9068-adcf735b4240"),
    (70, "7b5377b0-3f38-4103-8ad2-90fe89864c04"),
    (73, "ad37a656-079a-49f9-a493-7b739c9167d1"),
    (76, "f3917a3d-1d17-4ee2-90c5-683b072218fe"),
    (78, "4b650a35-8529-4695-89ed-8dc7a500a498"),
    (80, "48eb8242-1099-4c26-95d4-ef22b002457a"),
    (81, "c8b7e059-c60d-472e-ad64-3b04ae1166dc"),
    (82, "d1af70ea-a9a4-421a-b9cc-94b5e02f1788"),
    (85, "08f3a05f-5947-4089-a4c4-d4bcfaa6b7a0"),
    (86, "c714ab3a-da30-4603-bacd-d008800188b9"),
    (89, "ded28325-3447-4c56-860f-e497d6fb3577"),
    (91, "e961a717-6b25-4175-8a68-874d28190ee4"),
    (93, "d700d50d-c707-4dca-90dc-4528cddd0c80"),
    (95, "851e570a-e3de-4d84-bcfa-cc85578baa59"),
    (96, "cabe07ed-9eca-40ea-8ead-410ef5e83f91"),
    (97, "0a3cd321-3e76-4622-911b-0fda2e5d6b1a"),
    (98, "f2feb6a4-363c-4c09-a804-0db564eafd68"),
    (99, "3cef3a44-215e-4aed-8e3b-b1e3f08063b7"),
    (100, "50f58759-7bd6-406f-9b0d-5692beb2a926"),
    (101, "0b260a57-3f3a-4405-9f29-6d7a1012dbfb"),
    (102, "ed58682d-bc52-4baa-9eb0-4eb81e1edacc"),
    (110, "d0633230-7067-47a9-9dbf-ee11e0a2cdd6"),
    (111, "023e9d44-96ae-4eed-b912-244ee8c3b994"),
    (112, "305ac316-eef6-4446-960a-92d80d542f82"),
    (117, "65638e28-7f37-4fa7-b7b9-8c19bb609879"),
    (118, "3ff6b7a9-a5bd-4412-ad92-0cd0d45c0fee"),
    (120, "708b99c5-e4a7-49cb-a5cf-933c8d46470d"),
    (121, "0a65cb96-cb6e-4a6a-8aae-c1084f613456"),
    (122, "11af4e1a-5f45-467d-9aeb-46f4bb0bf034"),
    (123, "e142056d-56ab-4352-b091-b56054bd1359"),
    (124, "50ad0280-0819-4bd9-b275-5de32d3b5bcb"),
    (125, "65da0822-a48a-4a68-bbad-8ed1b835a834"),
    (127, "0bb3b44a-ede5-4db5-a520-4e844b0079c5"),
    (128, "7673d772-ef80-4f0f-a602-1bf4485c9b43"),
    (130, "c365c1c7-a3db-4d5e-a9a1-66f56eae7865"),
    (133, "7d4a7d1d-cac6-44a8-96e8-ea9584a70825"),
    (134, "dc22a632-937f-4e6a-b72f-ba0ff3f5ff97"),
    (135, "e2d69698-bc99-4e85-9880-67eaccd66e6c"),
    (136, "3f57289b-8c60-48be-bd80-01f8099ca449"),
    (138, "23dd907f-1261-4488-b21c-e9185af91d5e"),
    (139, "42d4198c-5895-4f0a-b0c0-424a66465d83"),
    (141, "a26649c6-1cb2-470a-871e-6910c64c3e53"),
    (145, "9e1fc53b-46ff-49a1-9d05-9e6faac34cc5"),
    (146, "840bfca7-4f7b-481a-8794-c560c340185d"),
    (147, "1dcc160f-c187-48c2-b68e-319bd4354f3d"),
    (149, "e0c10771-d627-4fd7-9694-05348e54ee36"),
    (150, "a0068077-79f4-461a-adfe-75c1a4148545"),
    (151, "e29834fd-413a-455c-a33e-c3915b07401c"),
    (152, "bda648d7-d618-4883-88f4-3466eabd860e"),
    (153, "50ec8903-b81f-4257-9450-1085afd2c319"),
    (154, "cf106601-ab4f-4af9-b045-5295fe67b37d"),
    (155, "5f982798-16b9-4051-ab57-cfc7ebdb2a91"),
    (156, "a0c07678-e491-4bbc-8f0b-07405144218f"),
    (158, "5a0c1adf-205e-4841-a666-7c3ef95def9d"),
    (162, "db4fd70a-2d37-40ea-873f-9433dc5e301f"),
]


def _fetch(url: str, sha256: str = None) -> str:
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{url}: sha256 {hashlib.sha256(data).hexdigest()} is not the pinned {sha256}; the source changed")
    return data.decode("utf-8")


def _row(rid, system, question, metadata):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    return {"id": rid, "messages": messages, "metadata": metadata}


def _browsecomp_decrypt(ciphertext_b64: str, password: str) -> str:
    # The decryption simple-evals ships with the file (browsecomp_eval.py).
    encrypted = base64.b64decode(ciphertext_b64)
    key = hashlib.sha256(password.encode()).digest()
    key = key * (len(encrypted) // len(key)) + key[: len(encrypted) % len(key)]
    return bytes(a ^ b for a, b in zip(encrypted, key)).decode()


def build_browsecomp(csv_text: str = None):
    rows = list(csv.DictReader(io.StringIO(csv_text or _fetch(BROWSECOMP_URL, BROWSECOMP_SHA256))))
    out = []
    for i, r in enumerate(rows):
        question = _browsecomp_decrypt(r["problem"], r["canary"])
        answer = _browsecomp_decrypt(r["answer"], r["canary"])
        out.append(_row(i, FORMAT_SYSTEM, question,
                        {"gt_final_answer": answer, "problem_topic": r["problem_topic"], "canary": r["canary"]}))
    return out


def build_deepsearchqa(csv_text: str = None):
    rows = list(csv.DictReader(io.StringIO(csv_text or _fetch(DSQA_URL))))
    return [
        _row(i, None, r["problem"], {"gt_final_answer": r["answer"], "answer_type": r["answer_type"],
                                     "problem_category": r["problem_category"]})
        for i, r in enumerate(rows)
    ]


def build_hle():
    from datasets import load_dataset

    ds = load_dataset("cais/hle", split="test", revision=HLE_REVISION)
    out = []
    for r in ds:
        if r["image"]:
            continue
        out.append(_row(r["id"], FORMAT_SYSTEM, r["question"], {
            "gt_final_answer": r["answer"], "answer_type": r["answer_type"], "author_name": r["author_name"],
            "rationale": r["rationale"], "raw_subject": r["raw_subject"], "category": r["category"],
            "canary": r["canary"],
        }))
    return out


def build_gaia():
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("gaia-benchmark/GAIA", "2023/validation/metadata.jsonl", repo_type="dataset",
                           revision=GAIA_REVISION)
    by_task = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            by_task[r["task_id"]] = r
    out = []
    for rid, task_id in GAIA_TEXT_TASKS:
        r = by_task.get(task_id)
        if r is None:
            raise ValueError(f"GAIA task {task_id} (row {rid}) is not in the validation set; the source changed")
        if r.get("file_name"):
            raise ValueError(f"GAIA task {task_id} (row {rid}) has an attached file; the source changed")
        out.append(_row(rid, GAIA_SYSTEM, r["Question"], {
            "gt_final_answer": r["Final answer"], "level": int(r["Level"]),
            "annotator_metadata": r["Annotator Metadata"],
        }))
    return out


BUILDERS = {
    "hle": ("hle_text.jsonl", build_hle),
    "gaia": ("gaia_text.jsonl", build_gaia),
    "browsecomp": ("browsecomp.jsonl", build_browsecomp),
    "deepsearchqa": ("deepsearchqa_v2.jsonl", build_deepsearchqa),
}
EXPECTED_ROWS = {"hle": 2158, "gaia": 103, "browsecomp": 1266, "deepsearchqa": 900}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--only", nargs="*", choices=list(BUILDERS), default=list(BUILDERS))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = {}
    for name in args.only:
        fname, build = BUILDERS[name]
        try:
            rows = build()
            if len(rows) != EXPECTED_ROWS[name]:
                raise ValueError(f"built {len(rows)} rows, expected {EXPECTED_ROWS[name]}; the source changed")
        except Exception as e:  # noqa: BLE001  report it and build the other sources
            failed[name] = f"{type(e).__name__}: {e}"
            print(f"{name}: FAILED ({failed[name][:500]})", file=sys.stderr)
            continue
        with open(out / fname, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} rows -> {out / fname}")
    if failed:
        sys.exit(f"not built: {', '.join(failed)}. For HLE and GAIA, accept the dataset's terms on Hugging Face and "
                 "run `hf auth login`, then run again with --only " + " ".join(failed))


if __name__ == "__main__":
    main()
