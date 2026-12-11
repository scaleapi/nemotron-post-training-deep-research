"""prepare_data.py: a failed source must not stop the others, and a changed download must be refused."""
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "prepare_data", Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"
)
prepare_data = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prepare_data)


def _rows(n):
    return [prepare_data._row(f"q{i}", None, f"question {i}", {}) for i in range(n)]


def _gated():
    raise PermissionError("gated dataset: accept the terms first")


def test_one_failed_source_builds_the_others_and_exits_nonzero(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(prepare_data, "BUILDERS", {
        "hle": ("hle_text.jsonl", lambda: _rows(3)),
        "gaia": ("gaia_text.jsonl", _gated),
        "browsecomp": ("browsecomp.jsonl", lambda: _rows(2)),
    })
    monkeypatch.setattr(prepare_data, "EXPECTED_ROWS", {"hle": 3, "gaia": 103, "browsecomp": 2})
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--out", str(tmp_path)])

    with pytest.raises(SystemExit) as stop:
        prepare_data.main()

    assert stop.value.code != 0
    assert "not built: gaia" in str(stop.value.code)
    assert "--only gaia" in str(stop.value.code)
    assert "gaia: FAILED (PermissionError" in capsys.readouterr().err
    assert len((tmp_path / "hle_text.jsonl").read_text().splitlines()) == 3
    assert len((tmp_path / "browsecomp.jsonl").read_text().splitlines()) == 2
    assert not (tmp_path / "gaia_text.jsonl").exists()


def test_wrong_row_count_counts_as_a_failed_source(monkeypatch, tmp_path):
    monkeypatch.setattr(prepare_data, "BUILDERS", {"hle": ("hle_text.jsonl", lambda: _rows(2))})
    monkeypatch.setattr(prepare_data, "EXPECTED_ROWS", {"hle": 3})
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--out", str(tmp_path)])

    with pytest.raises(SystemExit) as stop:
        prepare_data.main()

    assert "not built: hle" in str(stop.value.code)
    assert not (tmp_path / "hle_text.jsonl").exists()


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_refuses_a_download_with_another_sha256(monkeypatch):
    body = b"id,question\n1,changed upstream\n"
    monkeypatch.setattr(prepare_data.urllib.request, "urlopen", lambda url, timeout: _Response(body))

    with pytest.raises(ValueError, match="is not the pinned"):
        prepare_data._fetch("https://example.invalid/set.csv", sha256="0" * 64)


def test_fetch_accepts_the_pinned_sha256(monkeypatch):
    body = b"id,question\n1,as pinned\n"
    monkeypatch.setattr(prepare_data.urllib.request, "urlopen", lambda url, timeout: _Response(body))

    assert prepare_data._fetch("https://example.invalid/set.csv", sha256=hashlib.sha256(body).hexdigest()) == body.decode()


def test_rows_are_written_as_one_json_object_per_line(monkeypatch, tmp_path):
    monkeypatch.setattr(prepare_data, "BUILDERS", {"hle": ("hle_text.jsonl", lambda: _rows(1))})
    monkeypatch.setattr(prepare_data, "EXPECTED_ROWS", {"hle": 1})
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--out", str(tmp_path)])

    prepare_data.main()

    row = json.loads((tmp_path / "hle_text.jsonl").read_text())
    assert row == {"id": "q0", "messages": [{"role": "user", "content": "question 0"}], "metadata": {}}


def _fake_gaia(monkeypatch, tmp_path, rows):
    import types

    path = tmp_path / "metadata.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda *a, **k: str(path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)


def _gaia_row(task_id, question, file_name=""):
    return {"task_id": task_id, "Question": question, "Level": "2", "Final answer": "42",
            "file_name": file_name, "Annotator Metadata": {"Steps": "1"}}


def test_gaia_rows_are_picked_by_task_id_with_the_paper_ids(monkeypatch, tmp_path):
    _fake_gaia(monkeypatch, tmp_path, [_gaia_row("t-video", "watch this"), _gaia_row("t-b", "second"),
                                       _gaia_row("t-a", "first")])
    monkeypatch.setattr(prepare_data, "GAIA_TEXT_TASKS", [(1, "t-a"), (6, "t-b")])

    rows = prepare_data.build_gaia()

    assert [r["id"] for r in rows] == [1, 6]
    assert [r["messages"][-1]["content"] for r in rows] == ["first", "second"]
    assert rows[0]["messages"][0] == {"role": "system", "content": prepare_data.GAIA_SYSTEM}
    assert rows[0]["metadata"] == {"gt_final_answer": "42", "level": 2, "annotator_metadata": {"Steps": "1"}}


def test_gaia_refuses_a_missing_task_or_an_attached_file(monkeypatch, tmp_path):
    _fake_gaia(monkeypatch, tmp_path, [_gaia_row("t-a", "first", file_name="sheet.xlsx")])
    monkeypatch.setattr(prepare_data, "GAIA_TEXT_TASKS", [(1, "t-a")])
    with pytest.raises(ValueError, match="attached file"):
        prepare_data.build_gaia()

    monkeypatch.setattr(prepare_data, "GAIA_TEXT_TASKS", [(1, "t-gone")])
    with pytest.raises(ValueError, match="not in the validation set"):
        prepare_data.build_gaia()


def test_gaia_list_has_103_unique_tasks_in_id_order():
    ids = [rid for rid, _ in prepare_data.GAIA_TEXT_TASKS]
    tasks = [t for _, t in prepare_data.GAIA_TEXT_TASKS]
    assert len(ids) == 103 == len(set(tasks))
    assert ids == sorted(set(ids))
