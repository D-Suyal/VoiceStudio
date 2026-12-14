"""Recording kits: a teacher's folder in Google Drive, locked to its own recordings."""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

from lingo.core import taxonomy
from lingo.train import dataset, kit_progress, recording_kit, recording_page, recording_sheet

ROOT = Path(__file__).resolve().parents[2]
LINES = [
    {"id": "l001", "text": "पहली line", "emotion": "neutral", "intensity": 2},
    {"id": "l002", "text": "दूसरी line", "emotion": "excited", "intensity": 3},
    {"id": "l003", "text": "तीसरी line", "emotion": "serious", "intensity": 1},
]


def _script(tmp_path) -> Path:
    path = tmp_path / "script.json"
    path.write_text(json.dumps({"id": "scr_8100", "kind": "coverage", "language": "hi-en", "lines": LINES},
                               ensure_ascii=False), encoding="utf-8")
    return path


def _kit(tmp_path, teacher_id="priya", teacher="Priya Sharma"):
    return recording_kit.make(teacher_id, teacher, tmp_path / "drive", script=_script(tmp_path))


def tagged_wav(path: Path, comment: str | None, seconds: float = 2.0, rate: int = 48_000) -> None:
    """24-bit mono WAV laid out like the recording page writes it (LIST/INFO/ICMT before data)."""
    samples = 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * rate)) / rate)
    ints = np.round(samples * 8388607).astype(np.int32) & 0xFFFFFF
    pcm = np.stack([ints & 255, (ints >> 8) & 255, (ints >> 16) & 255], axis=1).astype(np.uint8).tobytes()
    chunks = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 3, 3, 24)
    if comment is not None:
        text = comment.encode("ascii") + b"\0"
        text += b"\0" * (len(text) % 2)
        info = b"INFO" + b"ICMT" + struct.pack("<I", len(text)) + text
        chunks += b"LIST" + struct.pack("<I", len(info)) + info
    chunks += b"data" + struct.pack("<I", len(pcm)) + pcm
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks)


# ── Making a kit ─────────────────────────────────────────────────────────────

def test_kit_folder_has_everything_the_teacher_needs(tmp_path):
    folder = _kit(tmp_path)
    assert folder.name == "lingo-recording-priya"
    assert {p.name for p in folder.iterdir()} == {"audio", "emotion", "kit.json", "script.json", "emotion-clips.json",
                                                  "progress.json", "record.html", recording_kit.README}
    kit = json.loads((folder / "kit.json").read_text(encoding="utf-8"))
    assert kit["teacher"] == "Priya Sharma" and kit["script_id"] == "scr_8100"
    assert re.fullmatch(r"priya-[0-9a-f]{8}", kit["kit_id"]) and dataset.kit_id(folder) == kit["kit_id"]
    page = json.loads(re.search(r"const DATA = (\{.*?\});\n", (folder / "record.html").read_text(encoding="utf-8"),
                                re.S).group(1))
    assert page["kit"] == {"kit_id": kit["kit_id"], "teacher": "Priya Sharma"} and len(page["lines"]) == 3
    assert [c["id"] for c in page["clips"]] == taxonomy.emotion_ids()
    assert [s["id"] for s in page["steps"]] == kit_progress.STEP_IDS and page["progress"]["kit_id"] == kit["kit_id"]
    guide = (folder / recording_kit.README).read_text(encoding="utf-8")
    assert "Hello Priya Sharma" in guide and "lingo-recording-priya" in guide and "8\nemotion clips and 3 lines" in guide


def test_refreshing_a_kit_keeps_its_identity_and_recordings(tmp_path):
    folder = _kit(tmp_path)
    kit_id = dataset.kit_id(folder)
    tagged_wav(folder / "audio" / "l001.wav", f"lingo;kit={kit_id};line=l001")
    (folder / "script.json").write_text((folder / "script.json").read_text(encoding="utf-8").replace("पहली", "नई"),
                                        encoding="utf-8")
    again = _kit(tmp_path)
    assert dataset.kit_id(again) == kit_id and (again / "audio" / "l001.wav").is_file()
    assert "नई line" in (again / "record.html").read_text(encoding="utf-8")


def test_kits_are_separate_per_teacher(tmp_path):
    first, second = _kit(tmp_path), _kit(tmp_path, "ravi", "Ravi Kumar")
    assert first != second and dataset.kit_id(first) != dataset.kit_id(second)


@pytest.mark.parametrize("teacher_id, teacher, message", [
    ("Priya", "Priya", "lowercase"), ("../x", "Priya", "lowercase"), ("priya", "  ", "name"),
])
def test_bad_kit_requests_are_refused(tmp_path, teacher_id, teacher, message):
    with pytest.raises(recording_kit.KitError, match=message):
        recording_kit.make(teacher_id, teacher, tmp_path, script=_script(tmp_path))


def test_a_folder_that_is_not_a_kit_is_left_alone(tmp_path):
    other = tmp_path / "drive" / "lingo-recording-priya"
    other.mkdir(parents=True)
    (other / "notes.txt").write_text("mine")
    with pytest.raises(recording_kit.KitError, match="not a recording kit"):
        _kit(tmp_path)


def test_zip_and_command(tmp_path, capsys):
    out = tmp_path / "drive"
    assert recording_kit.main(["ravi", "--teacher", "Ravi Kumar", "--out", str(out), "--zip"]) == 0
    printed = capsys.readouterr().out
    assert "Kit ravi-" in printed and "Share this folder" in printed
    with zipfile.ZipFile(out / "lingo-recording-ravi.zip") as archive:
        names = set(archive.namelist())
    assert "lingo-recording-ravi/record.html" in names and "lingo-recording-ravi/kit.json" in names
    assert recording_kit.main(["Bad Id", "--teacher", "x", "--out", str(out)]) == 1


# ── Renamed and misplaced files are caught ───────────────────────────────────

def test_the_page_tag_is_read_back(tmp_path):
    tagged_wav(tmp_path / "a.wav", "lingo;kit=priya-1a2b3c4d;line=l001")
    tagged_wav(tmp_path / "b.wav", "recorded on a phone")
    tagged_wav(tmp_path / "c.wav", None)
    assert dataset.recording_tag(tmp_path / "a.wav") == {"kit": "priya-1a2b3c4d", "line": "l001"}
    assert dataset.recording_tag(tmp_path / "b.wav") == {} == dataset.recording_tag(tmp_path / "c.wav")


def test_renamed_and_misplaced_takes_block_training(tmp_path):
    folder = _kit(tmp_path)
    kit_id = dataset.kit_id(folder)
    tagged_wav(folder / "audio" / "l001.wav", f"lingo;kit={kit_id};line=l001")
    tagged_wav(folder / "audio" / "l002.wav", f"lingo;kit={kit_id};line=l003")     # renamed
    tagged_wav(folder / "audio" / "l003.wav", "lingo;kit=ravi-00000000;line=l003")  # another kit
    assert dataset.recording_status(folder / "audio" / "l001.wav", "l001", kit_id)["state"] == "ok"
    renamed = dataset.recording_status(folder / "audio" / "l002.wav", "l002", kit_id)
    assert renamed["state"] == "wrong_line" and "l003" in renamed["message"]
    assert dataset.recording_status(folder / "audio" / "l003.wav", "l003", kit_id)["state"] == "wrong_kit"
    report = dataset.check(folder)
    assert any("l002" in e and "renamed" in e for e in report.errors)
    assert any("l003" in e and "another recording kit" in e for e in report.errors)
    sheet, counts = recording_sheet.rows(folder)
    status = {row[0]: row[7] for row in sheet[1:]}
    assert status == {"l001": "Done", "l002": recording_sheet.STATUS["wrong_line"],
                      "l003": recording_sheet.STATUS["wrong_kit"]}


def test_untagged_files_from_other_recorders_still_count(tmp_path):
    folder = _kit(tmp_path)
    tagged_wav(folder / "audio" / "l001.wav", None)
    assert dataset.recording_status(folder / "audio" / "l001.wav", "l001", dataset.kit_id(folder))["state"] == "ok"


# ── In a real browser ────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["kit", "wrongkit"])
def test_kit_page_in_a_real_browser(tmp_path, mode):
    node = shutil.which("node")
    if node is None or not (ROOT / "node_modules" / "playwright").is_dir():
        pytest.skip("needs node and the repository's Playwright")
    folder = _kit(tmp_path)
    kit_progress.mark(folder, "consent", "signed", date="2026-12-01")
    kit_progress.write(folder)
    out = tmp_path / "out"
    out.mkdir()
    done = subprocess.run([node, str(Path(__file__).with_name("recording_page_check.js")), str(ROOT),
                           str(folder / recording_page.PAGE), str(out), mode],
                          capture_output=True, text=True, timeout=180, check=False)
    if done.returncode == 3:
        pytest.skip("no browser for Playwright")
    assert done.returncode == 0, done.stdout + done.stderr
    if mode == "kit":
        saved = out / "l001.wav"
        assert dataset.recording_tag(saved) == {"kit": dataset.kit_id(folder), "line": "l001"}
        assert dataset.recording_status(saved, "l001", dataset.kit_id(folder))["state"] == "ok"
